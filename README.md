# Dynamic Pricing & Demand Elasticity Engine

An end-to-end causal econometric and machine learning pricing engine built with **Python** and **SQL**. The system scrapes market telemetry, warehouses longitudinal panel data, estimates debiased price elasticity of demand using **Double Machine Learning (DoubleML / DoWhy)** and seasonality decomposition (**Statsmodels**), and computes revenue- and profit-maximizing daily prices via constrained optimization (**SciPy**).

## Project Structure

```text
dynamic_pricing_engine/
├── README.md
├── requirements.txt
├── .env.example
├── sql/
│   └── schema.sql               # PostgreSQL / SQLite DDL, indexes, and BI analytical views
├── src/
│   ├── __init__.py
│   ├── config.py                # Centralized configuration & database connection helper
│   ├── scraper.py               # Playwright market telemetry scraper + synthetic panel generator
│   ├── warehouse.py             # ETL loader & SQL panel feature aggregation
│   ├── elasticity_engine.py     # Seasonality decomposition & Causal Double ML elasticity estimator
│   ├── optimizer.py             # SciPy constrained revenue & margin optimization engine
│   └── bi_export.py             # BI-ready analytics & price recommendation exporter
├── app/
│   └── dashboard.py             # Streamlit interactive pricing simulator & elasticity inspector
├── data/
│   └── .gitkeep
└── tests/
    └── test_engine.py           # Pytest suite verifying causal recovery, elasticity bounds, and optimization
```

## Quickstart

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   playwright install chromium
   ```

2. **Initialize database & generate/scrape telemetry:**
   ```bash
   python -m src.warehouse --init --seed
   ```

3. **Estimate causal demand elasticity & run daily price optimization:**
   ```bash
   python -m src.elasticity_engine
   python -m src.optimizer
   python -m src.bi_export
   ```

4. **Launch interactive BI & pricing simulator:**
   ```bash
   streamlit run app/dashboard.py
   ```
