"""Builds a deliberately messy house-price dataset for demos and tests."""
import numpy as np
import pandas as pd


def make_house_data(n=3000, seed=7) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    cities = [f"City_{i:02d}" for i in range(40)]
    city_eff = dict(zip(cities, rng.normal(0, 60000, len(cities))))
    city = rng.choice(cities, n)
    sqft = rng.normal(1800, 500, n).clip(400, None).round()
    beds = rng.randint(1, 6, n)
    baths = rng.randint(1, 4, n)
    year_built = rng.randint(1950, 2020, n)
    dates = pd.to_datetime("2019-01-01") + pd.to_timedelta(rng.randint(0, 1500, n), unit="D")
    price = (90 * sqft + 15000 * beds + 9000 * baths + 600 * (year_built - 1950)
             + np.array([city_eff[c] for c in city]) + rng.normal(0, 25000, n)).round()
    df = pd.DataFrame({
        "house_id": np.arange(100000, 100000 + n),
        "city": city,
        "listing_date": [d.strftime(f) for d, f in zip(dates, rng.choice(["%Y-%m-%d", "%d/%m/%Y"], n))],
        "sqft": sqft, "bedrooms": beds, "bathrooms": baths, "year_built": year_built,
        "lot_size": [f"{int(v):,}" for v in rng.normal(6000, 1500, n).clip(500, None)],
        "has_garage": rng.choice(["Yes", "No", "yes", "N/A"], n, p=[.5, .3, .15, .05]),
        "condition": rng.choice(["Good", "Fair", "Poor", "good ", None], n, p=[.4, .3, .1, .1, .1]),
        "price": price,
    })
    df["price_in_thousands"] = (df["price"] / 1000).round(2)          # leakage: scaled copy of target
    # damage
    for c, frac in [("sqft", .04), ("bedrooms", .03), ("year_built", .02)]:
        df.loc[rng.rand(n) < frac, c] = np.nan
    df.loc[rng.choice(n, 12, replace=False), "sqft"] = 99999            # outliers
    df.loc[rng.choice(n, 6, replace=False), "price"] = 5e8
    df["sqft_copy"] = df["sqft"]                                        # exact duplicate column
    df = pd.concat([df, df.sample(60, random_state=1)], ignore_index=True)  # duplicates
    return df.sample(frac=1, random_state=3).reset_index(drop=True)


if __name__ == "__main__":
    make_house_data().to_csv("sample_house_prices.csv", index=False)
    print("written sample_house_prices.csv")
