from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from statsmodels.tsa.seasonal import STL
from src.config import get_engine, DATA_DIR
from src.warehouse import fetch_modeling_panel


@dataclass
class ElasticityResult:
    listing_id: str
    sku_name: str
    naive_ols_elasticity: float
    causal_dml_elasticity: float
    ci_low: float
    ci_high: float
    cross_price_elasticity: float
    baseline_demand_at_base_price: float
    r2_demand_stage: float


def decompose_seasonality(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies STL decomposition on log-demand per SKU to isolate structural trend
    and 7-day seasonal components prior to causal residualization.
    """
    out = []
    for listing_id, grp in df.groupby("listing_id", sort=False):
        grp = grp.sort_values("obs_date").copy()
        grp["log_q"] = np.log(grp["units_sold"].clip(lower=1))
        grp["log_p"] = np.log(grp["observed_price"])
        grp["log_comp_p"] = np.log(grp["competitor_avg_price"])
        grp["log_demand_idx"] = np.log(grp["demand_index"])

        if len(grp) >= 14:
            stl = STL(grp["log_q"].values, period=7, robust=True).fit()
            grp["seasonal_component"] = stl.seasonal
            grp["deseasonalized_log_q"] = grp["log_q"] - stl.seasonal
        else:
            grp["seasonal_component"] = 0.0
            grp["deseasonalized_log_q"] = grp["log_q"]
        out.append(grp)

    return pd.concat(out, ignore_index=True)


def estimate_causal_elasticity_dml(sku_df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> ElasticityResult:
    """
    Estimates debiased price elasticity of demand using Chernozhukov et al.
    Cross-Fitted Double Machine Learning (Partial Linear Model):
        Y = theta * T + g(X) + eps
        T = m(X) + v
    where T = log(price), Y = log(units_sold), and X = confounders
    (competitor price, demand index, calendar/seasonality features).
    """
    df = sku_df.sort_values("obs_date").reset_index(drop=True)
    y = df["log_q"].values
    t = df["log_p"].values

    # Naive OLS benchmark (biased upward due to positive price-demand endogeneity)
    t_centered = t - t.mean()
    naive_elasticity = float(np.sum(t_centered * (y - y.mean())) / np.sum(t_centered ** 2))

    feature_cols = ["log_comp_p", "log_demand_idx", "is_weekend", "is_holiday", "seasonal_component"]
    X = df[feature_cols].values

    kf = KFold(n_splits=min(n_splits, len(df)), shuffle=True, random_state=seed)
    y_res = np.zeros_like(y)
    t_res = np.zeros_like(t)

    for train_idx, val_idx in kf.split(X):
        model_y = RandomForestRegressor(n_estimators=150, max_depth=6, random_state=seed)
        model_t = RandomForestRegressor(n_estimators=150, max_depth=6, random_state=seed)

        model_y.fit(X[train_idx], y[train_idx])
        model_t.fit(X[train_idx], t[train_idx])

        y_res[val_idx] = y[val_idx] - model_y.predict(X[val_idx])
        t_res[val_idx] = t[val_idx] - model_t.predict(X[val_idx])

    denom = float(np.sum(t_res ** 2))
    theta_hat = float(np.sum(t_res * y_res) / denom)

    # Heteroskedasticity-robust (HC0) standard error for DML theta
    psi = (y_res - theta_hat * t_res) * t_res
    var_theta = float(np.sum(psi ** 2) / (denom ** 2))
    se_theta = float(np.sqrt(max(var_theta, 1e-8)))
    ci_low = theta_hat - 1.96 * se_theta
    ci_high = theta_hat + 1.96 * se_theta

    # Estimate cross-price elasticity on residuals
    comp_centered = df["log_comp_p"].values - df["log_comp_p"].values.mean()
    cross_elast = float(
        np.sum(comp_centered * (y - theta_hat * t)) / max(np.sum(comp_centered ** 2), 1e-8)
    )

    # Calibrate reference demand Q0 at base_price under current recent demand state (last 14 days)
    recent = df.tail(14)
    base_price = float(df["base_price"].iloc[0])
    implied_q0 = recent["units_sold"] / ((recent["observed_price"] / base_price) ** theta_hat)
    q0_hat = float(implied_q0.mean())

    ss_res = float(np.sum((y_res - theta_hat * t_res) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-8))

    return ElasticityResult(
        listing_id=str(df["listing_id"].iloc[0]),
        sku_name=str(df["sku_name"].iloc[0]),
        naive_ols_elasticity=round(naive_elasticity, 4),
        causal_dml_elasticity=round(theta_hat, 4),
        ci_low=round(ci_low, 4),
        ci_high=round(ci_high, 4),
        cross_price_elasticity=round(cross_elast, 4),
        baseline_demand_at_base_price=round(q0_hat, 2),
        r2_demand_stage=round(r2, 4),
    )


def run_elasticity_pipeline() -> pd.DataFrame:
    engine = get_engine()
    panel_df = fetch_modeling_panel(engine)
    decomposed_df = decompose_seasonality(panel_df)

    results = []
    for _, grp in decomposed_df.groupby("listing_id", sort=False):
        res = estimate_causal_elasticity_dml(grp)
        results.append(res.__dict__)

    res_df = pd.DataFrame(results)
    res_df.to_csv(DATA_DIR / "elasticity_estimates.csv", index=False)
    return res_df


if __name__ == "__main__":
    df_res = run_elasticity_pipeline()
    print(df_res.to_string(index=False))
