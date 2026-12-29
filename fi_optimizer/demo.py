"""Synthetic example data: a global corporate bond index and a buyable list.

Nothing in here is real. The shapes follow a global investment-grade corporate
index (about 18,000 bonds from about 2,100 issuers, large issuers with bonds in
several currencies), so the app can be tried without a data licence and the
tests exercise realistic sizes.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

RATINGS = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-"]

# sector: (share of issuers, typical rating position, share subordinated)
_SECTORS = {
    "Banking": (0.16, 4.8, 0.24),
    "Brokerage Asset Managers Exchanges": (0.03, 5.5, 0.04),
    "Finance Companies": (0.03, 7.0, 0.03),
    "Insurance": (0.08, 5.0, 0.28),
    "REITs": (0.07, 6.8, 0.00),
    "Financial Other": (0.02, 6.0, 0.02),
    "Basic Industry": (0.06, 7.2, 0.01),
    "Capital Goods": (0.07, 6.3, 0.01),
    "Communications": (0.06, 6.9, 0.06),
    "Consumer Cyclical": (0.08, 6.2, 0.01),
    "Consumer Non-Cyclical": (0.11, 5.8, 0.02),
    "Energy": (0.07, 6.6, 0.06),
    "Technology": (0.05, 5.6, 0.00),
    "Transportation": (0.03, 6.2, 0.00),
    "Industrial Other": (0.01, 6.5, 0.00),
    "Electric": (0.05, 6.4, 0.07),
    "Natural Gas": (0.01, 6.0, 0.03),
    "Utility Other": (0.01, 5.5, 0.02),
}

# home region: (share of issuers, currency mix of its bonds)
_REGIONS = {
    "US": (0.52, {"USD": 0.89, "EUR": 0.08, "GBP": 0.02, "CHF": 0.01}),
    "Europe": (0.27, {"EUR": 0.66, "USD": 0.22, "GBP": 0.09, "CHF": 0.03}),
    "UK": (0.05, {"GBP": 0.42, "USD": 0.33, "EUR": 0.25}),
    "Canada": (0.06, {"CAD": 0.62, "USD": 0.33, "EUR": 0.05}),
    "Japan": (0.04, {"USD": 0.52, "JPY": 0.33, "EUR": 0.15}),
    "Australia": (0.03, {"AUD": 0.45, "USD": 0.35, "EUR": 0.20}),
    "Asia ex Japan": (0.03, {"USD": 0.95, "EUR": 0.05}),
}

# currency: (value of one unit in USD, typical yield,
#            [(minimum amount, increment, share), ...])
_CURRENCIES = {
    "USD": (1.00, 0.050, [(2_000, 1_000, 0.62), (200_000, 1_000, 0.25),
                          (1_000, 1_000, 0.13)]),
    "EUR": (1.10, 0.034, [(100_000, 100_000, 0.55), (100_000, 1_000, 0.25),
                          (1_000, 1_000, 0.20)]),
    "GBP": (1.27, 0.052, [(100_000, 1_000, 0.75), (1_000, 1_000, 0.25)]),
    "CAD": (0.72, 0.042, [(2_000, 1_000, 0.70), (150_000, 1_000, 0.30)]),
    "JPY": (0.0067, 0.012, [(100_000_000, 100_000_000, 1.0)]),
    "AUD": (0.65, 0.050, [(10_000, 1_000, 0.60), (200_000, 1_000, 0.40)]),
    "CHF": (1.12, 0.014, [(5_000, 5_000, 1.0)]),
}


def _tickers(n: int, rng: np.random.Generator) -> list[str]:
    letters = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    seen: set[str] = set()
    while len(seen) < n:
        seen.add("".join(rng.choice(letters, size=rng.integers(3, 6))))
    return sorted(seen)


def demo_files(
    n_bonds: int = 18_000,
    n_issuers: int = 2_100,
    n_buyable: int = 12_000,
    seed: int = 1,
    as_of: date | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(benchmark, buyable)`` with the headers a real export has."""
    rng = np.random.default_rng(seed)
    as_of = as_of or date.today()

    # --- issuers ----------------------------------------------------------
    size = np.minimum(rng.lognormal(0.0, 1.5, n_issuers), 110.0)
    size = np.sort(size / size.sum())[::-1]
    size = np.minimum(size, 0.019)
    size /= size.sum()
    tickers = np.array(_tickers(n_issuers, rng))
    rng.shuffle(tickers)

    sector_names = list(_SECTORS)
    p_sector = np.array([_SECTORS[s][0] for s in sector_names])
    tilt = np.where(np.array(sector_names) == "Banking", 2.2, 1.0)
    issuer_sector = np.empty(n_issuers, dtype=object)
    big = np.arange(n_issuers) < n_issuers // 15
    issuer_sector[big] = rng.choice(
        sector_names, big.sum(), p=p_sector * tilt / (p_sector * tilt).sum())
    issuer_sector[~big] = rng.choice(
        sector_names, (~big).sum(), p=p_sector / p_sector.sum())

    region_names = list(_REGIONS)
    p_region = np.array([_REGIONS[r][0] for r in region_names])
    issuer_region = rng.choice(region_names, n_issuers, p=p_region / p_region.sum())
    rating_pos = np.array([_SECTORS[s][1] for s in issuer_sector])
    issuer_rating = np.clip(
        np.round(rng.normal(rating_pos, 1.7)), 0, len(RATINGS) - 1).astype(int)

    # --- bonds ------------------------------------------------------------
    counts = np.maximum(1, size ** 0.72)
    raw = size ** 0.72
    lo, hi = 0.0, 1e6
    for _ in range(80):  # scale so the counts add up to n_bonds
        mid = (lo + hi) / 2
        if np.maximum(1, np.round(raw * mid)).sum() > n_bonds:
            hi = mid
        else:
            lo = mid
    counts = np.maximum(1, np.round(raw * lo)).astype(int)
    counts[0] += n_bonds - counts.sum()
    who = np.repeat(np.arange(n_issuers), counts)
    n = len(who)

    currency = np.empty(n, dtype=object)
    for region in region_names:
        rows = np.where(issuer_region[who] == region)[0]
        mix = _REGIONS[region][1]
        currency[rows] = rng.choice(list(mix), len(rows), p=list(mix.values()))

    long_end = np.isin(currency, ["USD", "GBP", "CAD"])
    years = np.where(
        long_end & (rng.random(n) < 0.33),
        rng.uniform(15, 31, n),
        rng.gamma(2.1, 2.7, n) + 1.0,
    )
    very_long = long_end & (rng.random(n) < 0.02)
    years[very_long] = rng.uniform(31, 60, very_long.sum())
    years = np.clip(years, 1.0, 95.0)
    maturity = np.array([as_of + timedelta(days=int(y * 365.25) + 1) for y in years])

    base_yield = np.array([_CURRENCIES[c][1] for c in currency])
    y = np.maximum(base_yield + rng.normal(0, 0.006, n), 0.004)
    duration = (1 - (1 + y) ** -years) / y * rng.uniform(0.93, 1.0, n)
    duration = np.minimum(duration, years * 0.985)

    sub_share = np.array([_SECTORS[s][2] for s in issuer_sector])[who]
    subordinated = rng.random(n) < sub_share
    rating = np.clip(
        issuer_rating[who] + np.where(subordinated, rng.integers(1, 4, n), 0),
        0, len(RATINGS) - 1)

    amount = rng.lognormal(0.0, 0.45, n)
    per_issuer = np.bincount(who, weights=amount)
    weight = size[who] * amount / per_issuer[who]
    weight = 100 * weight / weight.sum()

    isin = np.array([f"XX{i:010d}" for i in range(n)])
    benchmark = pd.DataFrame({
        "ISIN": isin,
        "Security Name": [
            f"{t} {100 * c:.2f} {m:%m/%d/%y}"
            for t, c, m in zip(tickers[who], y, maturity)],
        "Ticker": tickers[who],
        "Currency": currency,
        "Maturity": pd.to_datetime(maturity),
        "Duration": duration.round(3),
        "Rating": np.array(RATINGS)[rating],
        "Sector Level 3": issuer_sector[who],
        "Seniority": np.where(subordinated, "Subordinated", "Senior"),
        "Index Weight (%)": weight,
    })
    benchmark = benchmark.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # --- what the desk can buy ---------------------------------------------
    chance = benchmark["Index Weight (%)"].to_numpy() ** 0.35
    pick = rng.choice(n, size=min(n_buyable, n), replace=False, p=chance / chance.sum())
    buyable = benchmark.iloc[np.sort(pick)][["ISIN", "Currency"]].copy()
    fx = np.array([_CURRENCIES[c][0] for c in buyable["Currency"]])
    local_price = np.clip(rng.normal(97.5, 7.0, len(buyable)), 55, 135)
    lots = np.empty((len(buyable), 2))
    for c in _CURRENCIES:
        rows = np.where(buyable["Currency"].to_numpy() == c)[0]
        kinds = _CURRENCIES[c][2]
        k = rng.choice(len(kinds), len(rows), p=[kind[2] for kind in kinds])
        lots[rows] = np.array([[kind[0], kind[1]] for kind in kinds])[k]
    buyable = pd.DataFrame({
        "ISIN": buyable["ISIN"].to_numpy(),
        "Dirty Price (base ccy)": (local_price * fx).round(5),
        "Min Amount": lots[:, 0].astype(int),
        "Min Increment": lots[:, 1].astype(int),
    })
    return benchmark, buyable


def demo_portfolio(
    benchmark: pd.DataFrame,
    buyable: pd.DataFrame,
    value: float = 500e6,
    n_bonds: int = 1_500,
    seed: int = 1,
    as_of: date | None = None,
) -> pd.DataFrame:
    """A portfolio to rebalance: it follows last month's index, and a few of its bonds have
    left the index since then."""
    rng = np.random.default_rng(seed)
    last_month = pd.Timestamp(as_of or date.today()) - pd.Timedelta(days=30)
    listed = benchmark.merge(buyable, on="ISIN", how="left")
    known = listed["Min Amount"].notna().to_numpy()
    chance = np.sqrt(listed["Index Weight (%)"].to_numpy()) * np.where(known, 1.0, 0.1)
    n_bonds = min(n_bonds, len(listed) // 2)
    held = np.sort(rng.choice(len(listed), n_bonds, replace=False, p=chance / chance.sum()))

    # --- weights: every group as heavy as in last month's index -----------------
    years = (listed["Maturity"] - last_month).dt.days / 365.25
    bucket = pd.cut(years, [0, 1, 3, 5, 7, 10, 15, 20, 30, 200], right=False).astype(str)
    groups = [listed["Currency"] + bucket, *(listed[c] for c in (
        "Rating", "Sector Level 3", "Seniority")), bucket, listed["Currency"]]
    codes = [pd.factorize(g)[0] for g in groups]
    index = listed["Index Weight (%)"].to_numpy()
    issuer = pd.factorize(listed["Ticker"])[0]
    most = np.bincount(issuer, weights=index) + 0.15
    weight = index[held] * 100 / index[held].sum()
    for _ in range(40):
        own = np.bincount(issuer[held], weights=weight, minlength=len(most))
        weight *= np.minimum(1.0, most / np.maximum(own, 1e-9))[issuer[held]]
        for code in codes:
            target = np.bincount(code, weights=index)
            own = np.bincount(code[held], weights=weight, minlength=len(target))
            weight *= (target / np.maximum(own, 1e-9))[code[held]]
    weight *= 100 / weight.sum()

    # --- nominals on the lots of each bond -----------------------------------------
    out = listed.iloc[held].reset_index(drop=True)
    fx = out["Currency"].map({c: v[0] for c, v in _CURRENCIES.items()})
    price = out["Dirty Price (base ccy)"].fillna(
        pd.Series(rng.normal(97.5, 7.0, len(out)), out.index) * fx).round(5)
    least = out["Min Amount"].fillna(1_000 / fx.clip(upper=1).round(2)).round(-3)
    step = out["Min Increment"].fillna(least)
    lots = np.round((weight * value / price - least) / step)
    out = pd.DataFrame({
        "ISIN": out["ISIN"], "Security Name": out["Security Name"], "Ticker": out["Ticker"],
        "Currency": out["Currency"], "Nominal": least + lots * step,
        "Dirty Price (base ccy)": price})[lots >= 0]

    # --- bonds that have fallen below one year and left the index --------------------
    gone = benchmark[benchmark["Currency"] == "USD"].sample(4, random_state=seed)
    left = pd.DataFrame({
        "ISIN": [f"XX99{i:08d}" for i in range(len(gone))],
        "Security Name": [f"{t} 3.10 {last_month + pd.Timedelta(days=362):%m/%d/%y}"
                          for t in gone["Ticker"]],
        "Ticker": gone["Ticker"].to_numpy(), "Currency": "USD",
        "Nominal": np.round(value * 0.0008, -3), "Dirty Price (base ccy)": 99.8})
    out = pd.concat([out, left], ignore_index=True)
    out["Market Value (base ccy)"] = (
        out["Nominal"] * out["Dirty Price (base ccy)"] / 100).round(2)
    return out
