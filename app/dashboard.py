import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import get_engine
from src.warehouse import init_schema, load_panel_data, fetch_modeling_panel
from src.scraper import generate_market_panel_telemetry
from src.elasticity_engine import decompose_seasonality, estimate_causal_elasticity_dml
from src.optimizer import optimize_sku_price, predict_demand

st.set_page_config(page_title="Dynamic Pricing & Demand Elasticity Engine", layout="wide")
st.title("Dynamic Pricing & Demand Elasticity Engine")
st.caption("Causal Double ML Elasticity Identification + Constrained SciPy Revenue/Margin Optimization")

engine = get_engine()
init_schema(engine)

try:
    panel_df = fetch_modeling_panel(engine)
except Exception:
    panel_df = pd.DataFrame()

if panel_df.empty:
    dim_df, raw_panel = generate_market_panel_telemetry(days=180)
    load_panel_data(engine, dim_df, raw_panel)
    panel_df = fetch_modeling_panel(engine)

decomposed_df = decompose_seasonality(panel_df)

skus = decomposed_df[["listing_id", "sku_name"]].drop_duplicates()
selected_sku = st.sidebar.selectbox(
    "Select SKU",
    options=skus["listing_id"].tolist(),
    format_func=lambda x: f"{x} — {skus.loc[skus['listing_id'] == x, 'sku_name'].iloc[0]}",
)
objective = st.sidebar.radio("Optimization Objective", ["profit", "revenue"], index=0)
min_margin = st.sidebar.slider("Minimum Gross Margin Guardrail (%)", 5, 50, 18) / 100.0

sku_df = decomposed_df[decomposed_df["listing_id"] == selected_sku].sort_values("obs_date")
est = estimate_causal_elasticity_dml(sku_df)
latest_row = sku_df.iloc[-1]
rec = optimize_sku_price(
    listing_row=latest_row,
    elasticity=est.causal_dml_elasticity,
    ci_low=est.ci_low,
    ci_high=est.ci_high,
    q0=est.baseline_demand_at_base_price,
    objective=objective,
    min_margin_pct=min_margin,
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Causal DML Elasticity", f"{est.causal_dml_elasticity:.3f}", f"Naive OLS: {est.naive_ols_elasticity:.3f}")
c2.metric("Current Price", f"${rec.current_price:.2f}")
c3.metric(
    "Recommended Price",
    f"${rec.recommended_price:.2f}",
    f"{((rec.recommended_price - rec.current_price) / rec.current_price) * 100:+.1f}%",
)
c4.metric("Projected Revenue Uplift", f"{rec.projected_revenue_uplift_pct:+.2f}%", f"Profit: ${rec.expected_profit:.2f}/day")

col_left, col_right = st.columns(2)

with col_left:
    price_grid = np.linspace(float(latest_row["min_price"]), float(latest_row["max_price"]), 80)
    demands = [
        predict_demand(p, float(latest_row["base_price"]), est.baseline_demand_at_base_price, rec.estimated_elasticity, int(latest_row["capacity_units"]))
        for p in price_grid
    ]
    revs = [p * q for p, q in zip(price_grid, demands)]
    profits = [(p - float(latest_row["unit_cost"])) * q for p, q in zip(price_grid, demands)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=price_grid, y=revs, name="Expected Revenue ($)", mode="lines"))
    fig.add_trace(go.Scatter(x=price_grid, y=profits, name="Expected Gross Profit ($)", mode="lines"))
    fig.add_vline(x=rec.recommended_price, line_dash="dash", line_color="green", annotation_text="Optimal Price")
    fig.add_vline(x=rec.current_price, line_dash="dot", line_color="gray", annotation_text="Current")
    fig.update_layout(title="Demand-Response Revenue & Profit Curve", xaxis_title="Price ($)", yaxis_title="USD / Day")
    st.plotly_chart(fig, use_container_width=True)

with col_right:
    fig_ts = px.line(
        sku_df.tail(60),
        x="obs_date",
        y=["observed_price", "competitor_avg_price"],
        title="60-Day Price vs. Competitor Telemetry",
        labels={"value": "Price ($)", "obs_date": "Date"},
    )
    st.plotly_chart(fig_ts, use_container_width=True)
