import pandas as pd
from src.scraper import generate_market_panel_telemetry
from src.elasticity_engine import decompose_seasonality, estimate_causal_elasticity_dml
from src.optimizer import optimize_sku_price


def test_causal_elasticity_recovers_negative_slope():
    dims, panel_df = generate_market_panel_telemetry(days=180, seed=42)
    merged = panel_df.merge(dims, on="listing_id")
    decomposed = decompose_seasonality(merged)

    sku_df = decomposed[decomposed["listing_id"] == "SKU-101"]
    res = estimate_causal_elasticity_dml(sku_df)

    # True elasticity for SKU-101 is -1.65; causal DML should recover negative elasticity near truth
    assert res.causal_dml_elasticity < -1.0
    assert abs(res.causal_dml_elasticity - (-1.65)) < 0.35


def test_price_optimizer_respects_margin_and_bounds():
    dims, panel_df = generate_market_panel_telemetry(days=120, seed=7)
    merged = panel_df.merge(dims, on="listing_id")
    decomposed = decompose_seasonality(merged)

    sku_df = decomposed[decomposed["listing_id"] == "SKU-102"].sort_values("obs_date")
    est = estimate_causal_elasticity_dml(sku_df)
    latest = sku_df.iloc[-1]

    rec = optimize_sku_price(
        listing_row=latest,
        elasticity=est.causal_dml_elasticity,
        ci_low=est.ci_low,
        ci_high=est.ci_high,
        q0=est.baseline_demand_at_base_price,
        objective="profit",
        min_margin_pct=0.20,
    )

    min_allowed_margin_price = float(latest["unit_cost"]) / (1.0 - 0.20)
    assert rec.recommended_price >= min_allowed_margin_price - 1e-2
    assert float(latest["min_price"]) <= rec.recommended_price <= float(latest["max_price"])
    assert rec.expected_profit > 0
