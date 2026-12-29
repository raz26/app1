"""From the input tables to the checked portfolio and its Excel file."""

from __future__ import annotations

from dataclasses import dataclass, replace

import pandas as pd

from .audit import audit
from .data import DataError, Inputs, Universe, prepare
from .optimizer import Progress, Result, optimize
from .rebalance import find_trades
from .report import workbook
from .settings import Settings


@dataclass
class Portfolio:
    universe: Universe
    settings: Settings
    result: Result
    checks: pd.DataFrame  # one row per limit, from the independent check
    excel: bytes

    @property
    def largest_overweight(self) -> float:
        rows = self.checks.set_index("Limit")
        return float(rows.at["Issuer overweight", "Largest deviation"])

    @property
    def failed(self) -> pd.DataFrame:
        return self.checks[self.checks["Status"] == "Not met"]


def build(inputs: Inputs, settings: Settings, files: dict[str, str] | None = None,
          progress: Progress | None = None, universe: Universe | None = None) -> Portfolio:
    """A new portfolio. A current one in the inputs does not matter."""
    if inputs.current is not None:
        inputs, universe = replace(inputs, current=None, current_columns={}), None
    return _run(optimize, inputs, settings, files, progress, universe)


def rebalance(inputs: Inputs, settings: Settings, files: dict[str, str] | None = None,
              progress: Progress | None = None, universe: Universe | None = None) -> Portfolio:
    """The trades from the current portfolio to a target portfolio that meets the limits."""
    if inputs.current is None:
        raise DataError("Select the file with the current portfolio first.")
    return _run(find_trades, inputs, settings, files, progress, universe)


def _run(solve, inputs, settings, files, progress, universe) -> Portfolio:
    """Optimize, write the Excel file, check that file, and add the findings to it."""
    report = progress or (lambda share, text: None)
    universe = universe or prepare(inputs, settings)
    result = solve(universe, settings, lambda share, text: report(share * 0.9, text))
    report(0.92, "Writing the Excel file")
    plain = workbook(universe, result, settings, inputs, files or {})
    report(0.96, "Checking every limit against the input files")
    checks = audit(plain, inputs, universe, settings)
    excel = workbook(universe, result, settings, inputs, files or {}, checks)
    report(1.0, "Done")
    return Portfolio(universe, settings, result, checks, excel)
