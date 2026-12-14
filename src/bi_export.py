import json
import pandas as pd
from src.config import get_engine, DATA_DIR


def export_bi_views() -> dict:
    """
    Queries SQL analytical views and writes BI-ready CSV/JSON payloads for
    Power BI, Tableau, or Metabase consumption.
    """
    engine = get_engine()
    perf_df = pd.read_sql("SELECT * FROM vw_bi_pricing_performance", engine)
    recs_df = pd.read_sql("SELECT * FROM vw_bi_latest_recommendations", engine)

    perf_path = DATA_DIR / "bi_pricing_performance.csv"
    recs_path = DATA_DIR / "bi_latest_recommendations.csv"
    summary_path = DATA_DIR / "bi_executive_summary.json"

    perf_df.to_csv(perf_path, index=False)
    recs_df.to_csv(recs_path, index=False)

    summary = {
        "total_skus_priced": int(recs_df["listing_id"].nunique()) if not recs_df.empty else 0,
        "total_baseline_daily_revenue": round(float(perf_df.groupby("obs_date")["revenue"].sum().tail(1).sum()), 2)
        if not perf_df.empty
        else 0.0,
        "total_projected_daily_revenue": round(float(recs_df["expected_revenue"].sum()), 2)
        if not recs_df.empty
        else 0.0,
        "total_projected_daily_profit": round(float(recs_df["expected_profit"].sum()), 2)
        if not recs_df.empty
        else 0.0,
        "avg_projected_uplift_pct": round(float(recs_df["projected_revenue_uplift_pct"].mean()), 2)
        if not recs_df.empty
        else 0.0,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(export_bi_views(), indent=2))
