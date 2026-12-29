"""Every number the user can change, in the units shown in the app.

Weights are in percent of the portfolio (0.20 means 0.20%), durations in years.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date


@dataclass(frozen=True)
class Limit:
    """Describes one hard limit for the app and the reports."""

    key: str
    label: str
    unit: str
    step: float
    help: str


LIMITS = (
    Limit("issuer", "Issuer overweight", "%", 0.01,
          "Largest overweight per ticker compared with the index, all "
          "currencies of the ticker added together. Never exceeded."),
    Limit("duration", "Duration", "years", 0.005,
          "Portfolio duration minus index duration. Cash counts as zero duration."),
    Limit("maturity", "Maturity bucket weight", "%", 0.01,
          "Active weight per maturity bucket."),
    Limit("currency", "Currency weight", "%", 0.01,
          "Active weight per currency."),
    Limit("currency_duration", "Currency duration", "years", 0.005,
          "Active duration per currency: weight times duration of the bonds in "
          "that currency, portfolio minus index."),
    Limit("rating", "Rating weight", "%", 0.05, "Active weight per rating."),
    Limit("sector", "Sector weight", "%", 0.05, "Active weight per sector."),
    Limit("seniority", "Seniority weight", "%", 0.05,
          "Active weight of senior and of subordinated bonds."),
)


MOST_CASH = 0.05  # percent; up to this much the portfolio counts as fully invested


@dataclass(frozen=True)
class Settings:
    # Hard limits. None switches a limit off; 0 means the deviation must be zero.
    issuer: float | None = 0.20
    duration: float | None = 0.02
    maturity: float | None = 0.10
    currency: float | None = 0.10
    currency_duration: float | None = 0.02
    rating: float | None = 0.50
    sector: float | None = 0.50
    seniority: float | None = 0.50

    # Size of the portfolio and of its positions
    max_bonds: int | None = 2000
    min_weight: float = 0.01
    max_bond_weight: float | None = None
    portfolio_value: float | None = None

    # Only for rebalancing
    turnover: float | None = None  # percent of the portfolio: purchases plus sales, by two
    cash_flow: float = 0.0         # base currency; above 0: to invest, below 0: to pay out

    # How the files are read
    bucket_edges: tuple[float, ...] = (1, 3, 5, 7, 10, 15, 20, 30)
    as_of: date = field(default_factory=date.today)
    merge_tickers: bool = True
    allow_off_index: bool = False
    price_per: float | None = None  # 100 or 1; None finds out from the prices

    def __post_init__(self) -> None:
        for limit in LIMITS:
            value = getattr(self, limit.key)
            if value is not None and not value >= 0:
                raise ValueError(f"{limit.label}: the limit must be 0 or more.")
        if self.max_bonds is not None and self.max_bonds < 1:
            raise ValueError("Maximum number of bonds must be at least 1.")
        if not 0 <= self.min_weight < 100:
            raise ValueError("Smallest position must be between 0 and 100%.")
        if self.max_bond_weight is not None and self.max_bond_weight < self.min_weight:
            raise ValueError("Largest position must not be below the smallest one.")
        if self.portfolio_value is not None and not self.portfolio_value > 0:
            raise ValueError("Portfolio value must be positive.")
        if self.turnover is not None and not self.turnover >= 0:
            raise ValueError("Maximum turnover must be 0 or more.")
        edges = self.bucket_edges
        if not edges or list(edges) != sorted(set(edges)) or edges[0] < 0:
            raise ValueError("Maturity bucket limits must be increasing numbers.")


def parse_edges(text: str) -> tuple[float, ...]:
    """Turn '1, 3, 5' into (1.0, 3.0, 5.0)."""
    parts = text.replace(";", " ").replace(",", " ").split()
    try:
        return tuple(float(p) for p in parts)
    except ValueError:
        raise ValueError(
            "Maturity bucket limits must be numbers, for example 1, 3, 5, 7."
        ) from None
