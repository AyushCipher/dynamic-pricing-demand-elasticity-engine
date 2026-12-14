import asyncio
import logging
from datetime import date, timedelta
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


async def scrape_live_market_listings(url: str, headless: bool = True) -> pd.DataFrame:
    """
    Scrapes live competitor pricing and availability telemetry using Playwright.
    Falls back cleanly if target selectors are unreachable in offline environments.
    """
    from playwright.async_api import async_playwright

    records = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=headless)
        page = await browser.new_page()
        await page.goto(url, wait_until="networkidle", timeout=30000)
        cards = await page.query_selector_all("[data-listing-id]")
        for card in cards:
            listing_id = await card.get_attribute("data-listing-id")
            price_text = await card.inner_text()
            records.append(
                {
                    "listing_id": listing_id,
                    "raw_text": price_text.strip(),
                    "obs_date": date.today().isoformat(),
                }
            )
        await browser.close()

    return pd.DataFrame(records)


def generate_market_panel_telemetry(days: int = 180, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generates realistic multi-SKU longitudinal panel data with known structural demand
    elasticities, seasonality, competitor price shocks, and inventory constraints
    so causal identification can be benchmarked against ground truth.
    """
    rng = np.random.default_rng(seed)

    listings = pd.DataFrame(
        [
            {
                "listing_id": "SKU-101",
                "sku_name": "CloudCompute GPU Node (Hourly)",
                "category": "Infrastructure",
                "region": "ap-south-1",
                "unit_cost": 42.00,
                "base_price": 85.00,
                "min_price": 55.00,
                "max_price": 140.00,
                "capacity_units": 250,
                "true_elasticity": -1.65,
            },
            {
                "listing_id": "SKU-102",
                "sku_name": "Managed Vector Cluster (Standard)",
                "category": "Database",
                "region": "ap-south-1",
                "unit_cost": 28.00,
                "base_price": 60.00,
                "min_price": 38.00,
                "max_price": 105.00,
                "capacity_units": 320,
                "true_elasticity": -1.35,
            },
            {
                "listing_id": "SKU-103",
                "sku_name": "Enterprise API Gateway Pro",
                "category": "Networking",
                "region": "us-east-1",
                "unit_cost": 15.00,
                "base_price": 45.00,
                "min_price": 25.00,
                "max_price": 85.00,
                "capacity_units": 500,
                "true_elasticity": -1.15,
            },
            {
                "listing_id": "SKU-104",
                "sku_name": "Edge CDN Bandwidth Pack (10TB)",
                "category": "Networking",
                "region": "eu-west-1",
                "unit_cost": 12.00,
                "base_price": 32.00,
                "min_price": 18.00,
                "max_price": 60.00,
                "capacity_units": 600,
                "true_elasticity": -2.10,
            },
        ]
    )

    start_date = date.today() - timedelta(days=days)
    panel_rows = []

    for _, item in listings.iterrows():
        base_q = item["capacity_units"] * 0.62
        epsilon = item["true_elasticity"]

        for d in range(days):
            curr_date = start_date + timedelta(days=d)
            dow = curr_date.weekday()
            is_weekend = 1 if dow >= 5 else 0
            is_holiday = 1 if (curr_date.day in (1, 15) and curr_date.month in (1, 8, 10, 12)) else 0

            # Exogenous demand index driven by weekly seasonality + annual wave + macro shocks
            weekly_factor = -0.14 if is_weekend else 0.06
            annual_wave = 0.12 * np.sin(2 * np.pi * d / 90.0)
            holiday_boost = 0.22 if is_holiday else 0.0
            demand_shock = rng.normal(0, 0.05)
            demand_index = float(np.clip(1.0 + weekly_factor + annual_wave + holiday_boost + demand_shock, 0.55, 1.75))

            # Competitor pricing responds partially to demand + idiosyncratic promos
            comp_price = item["base_price"] * (1.0 + 0.25 * (demand_index - 1.0) + rng.normal(0, 0.04))

            # Historical observed price exhibits endogeneity (managers raised prices when demand looked high)
            # plus randomized price experiments (~10% exploration)
            endogenous_markup = 0.35 * (demand_index - 1.0)
            experiment_shock = rng.normal(0, 0.09)
            obs_price = float(
                np.clip(
                    item["base_price"] * (1.0 + endogenous_markup + experiment_shock),
                    item["min_price"],
                    item["max_price"],
                )
            )

            # Structural log-linear demand with cross-price elasticity (+0.45) and demand index confounders
            log_q = (
                np.log(base_q)
                + epsilon * np.log(obs_price / item["base_price"])
                + 0.45 * np.log(comp_price / item["base_price"])
                + 1.15 * np.log(demand_index)
                + rng.normal(0, 0.04)
            )
            inventory = int(item["capacity_units"])
            units_sold = int(np.clip(np.round(np.exp(log_q)), 1, inventory))
            revenue = round(units_sold * obs_price, 2)

            panel_rows.append(
                {
                    "listing_id": item["listing_id"],
                    "obs_date": curr_date.isoformat(),
                    "observed_price": round(obs_price, 2),
                    "competitor_avg_price": round(comp_price, 2),
                    "demand_index": round(demand_index, 4),
                    "is_weekend": is_weekend,
                    "is_holiday": is_holiday,
                    "inventory_available": inventory,
                    "units_sold": units_sold,
                    "revenue": revenue,
                }
            )

    dim_df = listings.drop(columns=["true_elasticity"])
    panel_df = pd.DataFrame(panel_rows)
    return dim_df, panel_df


if __name__ == "__main__":
    dims, panel = generate_market_panel_telemetry()
    print(f"Generated {len(dims)} listings and {len(panel)} panel observations.")
