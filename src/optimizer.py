from dataclasses import dataclass
from datetime import date
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sqlalchemy import text
from src.config import get_engine, DATA_DIR, DEFAULT_MIN_MARGIN_PCT, MAX_DAILY_PRICE_CHANGE_PCT
from src.warehouse import fetch_modeling_panel
from src.elasticity_engine import decompose_seasonality, estimate_causal_elasticity_dml


@dataclass
class PriceRecommendation:
    listing_id: str
    target_date: str
    current_price: float
    estimated_elasticity: float
    elasticity_ci_low: float
    elasticity_ci_high: float
    recommended_price: float
    expected_units: float
    expected_revenue: float
    expected_profit: float
    baseline_revenue: float
    projected_revenue_uplift_pct: float
    model_version: str = "DML-SciPy-v1.0"


def predict_demand(
    price: float,
    base_price: float,
    q0: float,
    elasticity: float,
    capacity: int,
) -> float:
    raw_q = q0 * ((price / base_price) ** elasticity)
    return float(np.clip(raw_q, 0.0, float(capacity)))


def optimize_sku_price(
    listing_row: pd.Series,
    elasticity: float,
    ci_low: float,
    ci_high: float,
    q0: float,
    objective: str = "profit",
    min_margin_pct: float = DEFAULT_MIN_MARGIN_PCT,
    max_change_pct: float = MAX_DAILY_PRICE_CHANGE_PCT,
) -> PriceRecommendation:
    """
    Solves constrained single-SKU price optimization using bounded Brent scalar minimization:
        max_P  (P - c) * Q(P)   [or P * Q(P) when objective='revenue']
    subject to:
        - Floor price >= max(min_price, unit_cost / (1 - min_margin_pct))
        - Guardrail bounds within +/- max_change_pct of current price
        - Demand Q(P) <= available capacity
    """
    current_price = float(listing_row["observed_price"])
    base_price = float(listing_row["base_price"])
    unit_cost = float(listing_row["unit_cost"])
    capacity = int(listing_row["capacity_units"])

    margin_floor = unit_cost / max(1.0 - min_margin_pct, 0.05)
    guardrail_low = current_price * (1.0 - max_change_pct)
    guardrail_high = current_price * (1.0 + max_change_pct)

    lower_bound = max(float(listing_row["min_price"]), margin_floor, guardrail_low)
    upper_bound = min(float(listing_row["max_price"]), guardrail_high)
    if lower_bound >= upper_bound:
        lower_bound = float(listing_row["min_price"])
        upper_bound = float(listing_row["max_price"])

    # Guard against non-negative/anomalous elasticity estimates
    eff_elasticity = min(elasticity, -0.25)

    def neg_objective(p: float) -> float:
        q = predict_demand(p, base_price, q0, eff_elasticity, capacity)
        if objective == "revenue":
            return -(p * q)
        return -((p - unit_cost) * q)

    opt = minimize_scalar(neg_objective, bounds=(lower_bound, upper_bound), method="bounded")
    rec_price = round(float(opt.x), 2)

    exp_units = predict_demand(rec_price, base_price, q0, eff_elasticity, capacity)
    exp_rev = rec_price * exp_units
    exp_profit = (rec_price - unit_cost) * exp_units

    base_units = predict_demand(current_price, base_price, q0, eff_elasticity, capacity)
    base_rev = current_price * base_units
    uplift_pct = ((exp_rev - base_rev) / max(base_rev, 1e-6)) * 100.0

    return PriceRecommendation(
        listing_id=str(listing_row["listing_id"]),
        target_date=date.today().isoformat(),
        current_price=round(current_price, 2),
        estimated_elasticity=round(eff_elasticity, 4),
        elasticity_ci_low=round(ci_low, 4),
        elasticity_ci_high=round(ci_high, 4),
        recommended_price=rec_price,
        expected_units=round(exp_units, 2),
        expected_revenue=round(exp_rev, 2),
        expected_profit=round(exp_profit, 2),
        baseline_revenue=round(base_rev, 2),
        projected_revenue_uplift_pct=round(uplift_pct, 2),
    )


def run_daily_optimization(objective: str = "profit", persist_sql: bool = True) -> pd.DataFrame:
    engine = get_engine()
    panel_df = fetch_modeling_panel(engine)
    decomposed_df = decompose_seasonality(panel_df)

    recommendations = []
    for _, grp in decomposed_df.groupby("listing_id", sort=False):
        est = estimate_causal_elasticity_dml(grp)
        latest_row = grp.sort_values("obs_date").iloc[-1]
        rec = optimize_sku_price(
            listing_row=latest_row,
            elasticity=est.causal_dml_elasticity,
            ci_low=est.ci_low,
            ci_high=est.ci_high,
            q0=est.baseline_demand_at_base_price,
            objective=objective,
        )
        recommendations.append(rec.__dict__)

    rec_df = pd.DataFrame(recommendations)
    if persist_sql and not rec_df.empty:
        with engine.begin() as conn:
            conn.execute(
                text("DELETE FROM fact_price_recommendations WHERE target_date = :td"),
                {"td": date.today().isoformat()},
            )
        rec_df.to_sql("fact_price_recommendations", engine, if_exists="append", index=False)

    rec_df.to_csv(DATA_DIR / "price_recommendations.csv", index=False)
    return rec_df


if __name__ == "__main__":
    df_recs = run_daily_optimization(objective="profit")
    print(df_recs.to_string(index=False))
