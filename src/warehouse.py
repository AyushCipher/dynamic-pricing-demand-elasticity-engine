import argparse
import pandas as pd
from sqlalchemy import text
from src.config import get_engine, SQL_DIR, DATA_DIR
from src.scraper import generate_market_panel_telemetry


def init_schema(engine) -> None:
    schema_path = SQL_DIR / "schema.sql"
    raw_sql = schema_path.read_text(encoding="utf-8")
    statements = [stmt.strip() for stmt in raw_sql.split(";") if stmt.strip()]
    with engine.begin() as conn:
        for stmt in statements:
            conn.execute(text(stmt))


def load_panel_data(engine, dim_df: pd.DataFrame, panel_df: pd.DataFrame) -> None:
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM fact_market_panel"))
        conn.execute(text("DELETE FROM dim_listings"))

    dim_df.to_sql("dim_listings", engine, if_exists="append", index=False)
    panel_df.to_sql("fact_market_panel", engine, if_exists="append", index=False)


def fetch_modeling_panel(engine) -> pd.DataFrame:
    query = """
    SELECT
        p.listing_id,
        l.sku_name,
        l.category,
        l.region,
        l.unit_cost,
        l.base_price,
        l.min_price,
        l.max_price,
        l.capacity_units,
        p.obs_date,
        p.observed_price,
        p.competitor_avg_price,
        p.demand_index,
        p.is_weekend,
        p.is_holiday,
        p.inventory_available,
        p.units_sold,
        p.revenue
    FROM fact_market_panel p
    JOIN dim_listings l ON p.listing_id = l.listing_id
    ORDER BY p.listing_id, p.obs_date
    """
    return pd.read_sql(query, engine)


def main():
    parser = argparse.ArgumentParser(description="Warehouse initialization and ETL loader")
    parser.add_argument("--init", action="store_true", help="Initialize database DDL and views")
    parser.add_argument("--seed", action="store_true", help="Seed market panel telemetry")
    parser.add_argument("--days", type=int, default=180, help="Historical days to generate")
    args = parser.parse_args()

    engine = get_engine()
    if args.init:
        init_schema(engine)
        print("Database schema and BI views initialized.")

    if args.seed:
        dim_df, panel_df = generate_market_panel_telemetry(days=args.days)
        load_panel_data(engine, dim_df, panel_df)
        dim_df.to_csv(DATA_DIR / "dim_listings.csv", index=False)
        panel_df.to_csv(DATA_DIR / "fact_market_panel.csv", index=False)
        print(f"Loaded {len(dim_df)} listings and {len(panel_df)} panel rows into warehouse.")


if __name__ == "__main__":
    main()
