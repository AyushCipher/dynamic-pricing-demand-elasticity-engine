-- Dynamic Pricing & Demand Elasticity Engine Schema
-- Compatible with PostgreSQL and SQLite

CREATE TABLE IF NOT EXISTS dim_listings (
    listing_id VARCHAR(64) PRIMARY KEY,
    sku_name VARCHAR(255) NOT NULL,
    category VARCHAR(100) NOT NULL,
    region VARCHAR(100) NOT NULL,
    unit_cost NUMERIC(10, 2) NOT NULL,
    base_price NUMERIC(10, 2) NOT NULL,
    min_price NUMERIC(10, 2) NOT NULL,
    max_price NUMERIC(10, 2) NOT NULL,
    capacity_units INTEGER NOT NULL DEFAULT 100,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS fact_market_panel (
    panel_id INTEGER PRIMARY KEY AUTOINCREMENT,
    listing_id VARCHAR(64) NOT NULL,
    obs_date DATE NOT NULL,
    observed_price NUMERIC(10, 2) NOT NULL,
    competitor_avg_price NUMERIC(10, 2) NOT NULL,
    demand_index NUMERIC(8, 4) NOT NULL,
    is_weekend INTEGER NOT NULL DEFAULT 0,
    is_holiday INTEGER NOT NULL DEFAULT 0,
    inventory_available INTEGER NOT NULL,
    units_sold INTEGER NOT NULL,
    revenue NUMERIC(12, 2) NOT NULL,
    scraped_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (listing_id) REFERENCES dim_listings(listing_id),
    UNIQUE (listing_id, obs_date)
);

CREATE INDEX IF NOT EXISTS idx_panel_listing_date ON fact_market_panel(listing_id, obs_date);
CREATE INDEX IF NOT EXISTS idx_panel_obs_date ON fact_market_panel(obs_date);

CREATE TABLE IF NOT EXISTS fact_price_recommendations (
    rec_id INTEGER PRIMARY KEY AUTOINCREMENT,
    listing_id VARCHAR(64) NOT NULL,
    target_date DATE NOT NULL,
    current_price NUMERIC(10, 2) NOT NULL,
    estimated_elasticity NUMERIC(8, 4) NOT NULL,
    elasticity_ci_low NUMERIC(8, 4),
    elasticity_ci_high NUMERIC(8, 4),
    recommended_price NUMERIC(10, 2) NOT NULL,
    expected_units NUMERIC(10, 2) NOT NULL,
    expected_revenue NUMERIC(12, 2) NOT NULL,
    expected_profit NUMERIC(12, 2) NOT NULL,
    baseline_revenue NUMERIC(12, 2) NOT NULL,
    projected_revenue_uplift_pct NUMERIC(8, 4) NOT NULL,
    model_version VARCHAR(50) NOT NULL,
    generated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (listing_id) REFERENCES dim_listings(listing_id)
);

-- Analytical BI View: Historical Pricing & Elasticity Performance
CREATE VIEW IF NOT EXISTS vw_bi_pricing_performance AS
SELECT
    l.listing_id,
    l.sku_name,
    l.category,
    l.region,
    l.unit_cost,
    p.obs_date,
    p.observed_price,
    p.competitor_avg_price,
    ROUND(p.observed_price / NULLIF(p.competitor_avg_price, 0), 4) AS price_index_vs_comp,
    p.demand_index,
    p.units_sold,
    p.revenue,
    ROUND(p.revenue - (p.units_sold * l.unit_cost), 2) AS realized_gross_profit
FROM fact_market_panel p
JOIN dim_listings l ON p.listing_id = l.listing_id;

-- Analytical BI View: Latest Optimization Recommendations & Uplift
CREATE VIEW IF NOT EXISTS vw_bi_latest_recommendations AS
SELECT
    r.rec_id,
    l.listing_id,
    l.sku_name,
    l.category,
    l.region,
    r.target_date,
    r.current_price,
    r.recommended_price,
    ROUND(((r.recommended_price - r.current_price) / NULLIF(r.current_price, 0)) * 100, 2) AS price_delta_pct,
    r.estimated_elasticity,
    r.expected_units,
    r.expected_revenue,
    r.expected_profit,
    r.projected_revenue_uplift_pct,
    r.model_version,
    r.generated_at
FROM fact_price_recommendations r
JOIN dim_listings l ON r.listing_id = l.listing_id;
