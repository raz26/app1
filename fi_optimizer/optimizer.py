"""Builds the portfolio.

The task is a linear program with a few yes/no and whole-number decisions. HiGHS,
the solver that ships with SciPy, handles both, so one optimizer is enough:

1. ``choose`` finds the bonds and their weights. All limits are part of the
   linear program. Bonds beyond the maximum number, and positions below the
   smallest size, are removed (or raised to that size) step by step, and the
   remaining portfolio is optimized again each time.
2. ``to_lots`` (only for nominals) puts every position on its lot grid with an
   integer program in which all limits still apply.

The issuer limit, the maximum number of bonds and the money available are never
exceeded. If the other limits cannot all be met, the result is the portfolio with
the smallest total violation. Whether a limit holds is decided by ``audit``, not
in here.

All weights in this module are in percent of the portfolio.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from .data import CATEGORIES, DataError, Universe
from .settings import MOST_CASH, Settings

ZERO = 1e-7       # smaller weights are solver noise
MARGIN = 1e-5     # limits are tightened by this much, so noise cannot break them
SMALL_CASH = 0.02  # percent that may be left over by rounding to lots

# Costs in the objective, per 1% of weight
MISMATCH = 10.0       # deviation from the index in duration, buckets, currency, ...
VIOLATION = 1_000.0   # deviation beyond a hard limit
UNINVESTED = 5_000.0  # money left over
CASH = 50.0           # money left over, up to SMALL_CASH
SECOND_BOND = 0.03    # putting more than a normal position into one bond
MOVE = 0.5            # changing a weight while rounding to lots

# The search for whole lots stops once at most this much could still be gained: 0.6 is
# a total mismatch of 0.06%. Proving more takes long and changes nothing that matters.
GOOD_ENOUGH = 0.6

# An issuer's first step of overweight is cheap and every further step costs more.
# This spreads the overweight over many issuers instead of a few at the limit.
OVER_STEPS = 8
UNDER_STEPS = ((0.25, 0.125), (0.25, 0.375), (0.5, 0.75), (1.0, 1.5), (2.0, 3.0), (np.inf, 5.0))

Progress = Callable[[float, str], None]


@dataclass
class Result:
    holdings: pd.DataFrame  # one row per bond bought, with "weight" in percent
    nominal: bool           # True: "nominal" and "value" are filled as well
    cash: float             # percent of the portfolio
    reasons: list[str]      # why some limits or bonds are out of reach
    seconds: float


@dataclass
class _Band:
    """One target: the sum of coef * weight over some bonds should be ``target``."""

    key: str
    label: str
    rows: np.ndarray
    coef: np.ndarray
    target: float
    limit: float
    cost: float


class _Columns:
    """Collects the columns of a linear program block by block."""

    def __init__(self) -> None:
        self._blocks, self._cost, self._high, self._whole, self.size = [], [], [], [], 0

    def add(self, matrix, cost=0.0, high=np.inf, whole=False) -> slice:
        count = matrix.shape[1]
        self._blocks.append(matrix)
        for store, value in ((self._cost, cost), (self._high, high), (self._whole, whole)):
            store.append(np.broadcast_to(np.asarray(value, dtype=float), count))
        self.size += count
        return slice(self.size - count, self.size)

    def finish(self) -> None:
        self.matrix = sp.hstack(self._blocks, format="csc")
        self.cost, self.high, self.whole = map(
            np.concatenate, (self._cost, self._high, self._whole))


def optimize(universe: Universe, settings: Settings, progress: Progress | None = None) -> Result:
    start = time.perf_counter()
    report = progress or (lambda share, text: None)
    nominal = universe.has_lots and settings.portfolio_value is not None
    report(0.02, "Setting up the problem")
    model = _Model(universe, settings, nominal)
    weights = model.choose(report)
    if nominal:
        report(0.75, "Rounding to minimum amounts and increments")
        weights, nominals = model.to_lots(weights)
    report(1.0, "Done")

    held = np.flatnonzero(weights > ZERO)
    holdings = model.buy.iloc[held].assign(weight=weights[held])
    if nominal:
        holdings["nominal"] = nominals[held]
        holdings["value"] = holdings["nominal"] * holdings["price"]
    return Result(
        holdings=holdings.sort_values("weight", ascending=False, kind="stable", ignore_index=True),
        nominal=nominal, cash=100 - float(weights[held].sum()),
        reasons=model.reasons(weights), seconds=time.perf_counter() - start)


class _Model:
    def __init__(self, universe: Universe, settings: Settings, nominal: bool) -> None:
        self.settings, self.nominal = settings, nominal
        bonds = universe.bonds
        self.buy = buy = bonds[bonds["can_buy"]].reset_index(drop=True)
        self.n = n = len(buy)
        self.max_bonds = min(settings.max_bonds or n, n)

        # Issuers. The limit is measured against the weights from the file and covers
        # every index bond of the issuer, whether it can be bought or not.
        room = np.inf if settings.issuer is None else max(settings.issuer - MARGIN, 0.0)
        self.issuer, names = pd.factorize(buy["issuer"])
        self.issuer_index = (
            bonds.groupby("issuer")["index_weight"].sum().reindex(names).to_numpy(float))
        self.issuer_cap = np.minimum(self.issuer_index + room, 100.0)
        # Issuers written with several tickers: the limit also holds for each ticker.
        self.ticker = np.full(n, -1)
        self.ticker_cap = np.empty(0)
        split = buy["issuer"].isin(universe.merged).to_numpy()
        if split.any():
            self.ticker[split], tickers = pd.factorize(buy.loc[split, "ticker"])
            index = bonds.groupby("ticker")["index_weight"].sum().reindex(tickers)
            self.ticker_cap = np.minimum(index.to_numpy(float) + room, 100.0)

        # Largest and smallest position per bond
        self.cap = self.issuer_cap[self.issuer].copy()
        self.cap[split] = np.minimum(self.cap[split], self.ticker_cap[self.ticker[split]])
        if settings.max_bond_weight is not None:
            self.cap = np.minimum(self.cap, settings.max_bond_weight)
        self.least = np.full(n, max(settings.min_weight, 10 * ZERO))
        if nominal:
            unit = buy["price"].to_numpy(float) * 100 / settings.portfolio_value
            self.unit, self.piece = unit, buy["min_amount"].to_numpy(float)
            self.increment = buy["increment"].to_numpy(float)
            self.lot = self.increment * unit
            lots = np.ceil(np.maximum(self.least - self.piece * unit, 0) / self.lot - 1e-9)
            self.least = (self.piece + lots * self.increment) * unit
        self.fits = self.least <= self.cap
        if not self.fits.any():
            raise DataError(
                "No bond can be bought: the smallest possible position in every bond is larger "
                "than the issuer limit allows. Raise the issuer limit or the portfolio value.")
        self._set_bands(universe)
        self._set_program()

    # ----------------------------------------------------------------------
    # Targets and linear program
    # ----------------------------------------------------------------------

    def _set_bands(self, universe: Universe) -> None:
        bonds, settings, buy = universe.bonds, self.settings, self.buy
        weight = bonds["target_weight"]
        contribution = weight * bonds["duration"] / 100
        duration = buy["duration"].to_numpy(float) / 100
        per_year = MISMATCH * 100 / max(contribution.sum(), 0.5)

        def limit(key: str) -> float:
            value = getattr(settings, key)
            return np.inf if value is None else max(value - MARGIN, 0.0)

        self.bands = [_Band("duration", "Portfolio", np.arange(self.n), duration,
                            float(contribution.sum()), limit("duration"), per_year)]

        def add(key: str, column: str, values: pd.Series, coef: np.ndarray, cost: float) -> None:
            targets = values.groupby(bonds[column]).sum()
            place = buy[column].to_numpy()
            for label in universe.order[column]:
                rows = np.flatnonzero(place == label)
                self.bands.append(_Band(
                    key, label, rows, coef[rows], float(targets[label]), limit(key), cost))

        ones = np.ones(self.n)
        add("maturity", "bucket", weight, ones, MISMATCH)
        for column in CATEGORIES:
            if column in universe.available:
                add(column, column, weight, ones, MISMATCH)
        if "currency" in universe.available:
            add("currency_duration", "currency", contribution, duration, per_year / 2)
        self.targets = np.array([b.target for b in self.bands])
        self.limits = np.array([b.limit for b in self.bands])
        self.prices = np.array([b.cost for b in self.bands])

    def _set_program(self) -> None:
        """Rows: money, bands, issuers, tickers. All of them are equalities."""
        n, r = self.n, len(self.bands)
        j, t = len(self.issuer_cap), len(self.ticker_cap)
        self.rows = rows = 1 + r + j + t
        self.band_rows = slice(1, 1 + r)
        self.cap_rows = slice(1 + r, rows)
        self.caps = np.concatenate([self.issuer_cap, self.ticker_cap])

        split = np.flatnonzero(self.ticker >= 0)
        everyone = np.arange(n)
        self.per_bond = sp.csc_matrix((
            np.concatenate([np.ones(n), *(b.coef for b in self.bands), np.ones(n + len(split))]),
            (np.concatenate([np.zeros(n, int),
                             *(np.full(len(b.rows), 1 + k) for k, b in enumerate(self.bands)),
                             1 + r + self.issuer, 1 + r + j + self.ticker[split]]),
             np.concatenate([everyone, *(b.rows for b in self.bands), everyone, split]))),
            shape=(rows, n))

        def unit(first: int, count: int, sign: float = 1.0):
            k = np.arange(count)
            return sp.csc_matrix((np.full(count, sign), (first + k, k)), shape=(rows, count))

        self.program = program = _Columns()
        # Bond weights in two parts: a normal position, and anything beyond it at a small
        # cost, so that large issuers are held through several bonds.
        self.normal = np.minimum(np.maximum(
            self.buy["index_weight"].to_numpy(float) + 200 / self.max_bonds, self.least), self.cap)
        program.add(self.per_bond)
        program.add(self.per_bond, SECOND_BOND)
        # Deviations within the limits, violations beyond them, money left over
        for sign in (-1.0, 1.0):
            program.add(unit(1, r, sign), self.prices, self.limits)
            program.add(unit(1, r, sign), self.prices * VIOLATION / MISMATCH)
        program.add(unit(0, 1), UNINVESTED)
        # Issuers: overweight in steps up to the limit, underweight in steps down to zero
        scale = self.settings.issuer or 0.2
        rest = self.issuer_cap - self.issuer_index
        for step in range(OVER_STEPS):
            part = np.minimum(rest, scale / OVER_STEPS)
            rest = rest - part
            program.add(unit(1 + r, j, -1.0), (step + 0.5) / OVER_STEPS, part)
        if self.settings.issuer is None:
            program.add(unit(1 + r, j, -1.0), 1.5, rest)
        rest = self.issuer_index
        for size, cost in UNDER_STEPS:
            part = np.minimum(rest, size * scale)
            rest = rest - part
            program.add(unit(1 + r, j), cost, part)
        if t:
            program.add(unit(1 + r + j, t), 0.0, self.ticker_cap)
        program.finish()
        self.right = np.concatenate([[100.0], self.targets, self.issuer_index, self.ticker_cap])

    def _solve(self, low: np.ndarray, high: np.ndarray) -> np.ndarray:
        """The best weights with low <= weight <= high."""
        n, upper = self.n, self.program.high.copy()
        upper[:n] = np.minimum(self.normal, high)
        upper[n:2 * n] = high - upper[:n]
        lower = np.zeros(len(upper))
        lower[:n] = np.minimum(low, upper[:n])
        use = upper > 0
        found = linprog(
            self.program.cost[use], A_eq=self.program.matrix[:, use], b_eq=self.right,
            bounds=np.column_stack([lower[use], upper[use]]), method="highs-ds")
        if not found.success:
            raise RuntimeError(f"The solver stopped without a result: {found.message}")
        x = np.zeros(len(upper))
        x[use] = found.x
        return x[:n] + x[n:2 * n]

    def _gaps(self, weights: np.ndarray) -> np.ndarray:
        """How far each band is beyond its limit."""
        off = np.abs(self.per_bond[self.band_rows] @ weights - self.targets)
        return np.maximum(off - self.limits, 0.0)

    def _violation(self, weights: np.ndarray) -> float:
        """Total violation, in the units of the objective."""
        cash = max(100 - weights.sum() - SMALL_CASH, 0.0)
        return float(self._gaps(weights) @ self.prices) * VIOLATION / MISMATCH + UNINVESTED * cash

    # ----------------------------------------------------------------------
    # Step 1: which bonds, and how much of each
    # ----------------------------------------------------------------------

    def choose(self, report: Progress = lambda share, text: None) -> np.ndarray:
        """Weights with at most ``max_bonds`` positions, none below its smallest size."""
        low, high = np.zeros(self.n), np.where(self.fits, self.cap, 0.0)
        weights = self._solve(low, high)
        self.unavoidable = self._violation(weights)
        for turn in range(100):
            held = weights > ZERO
            extra = int(held.sum()) - self.max_bonds
            size = weights / self.least
            small = held & (low == 0) & (size < 1 - 1e-6)
            report(min(0.1 + turn * 0.06, 0.7), f"Choosing bonds, {held.sum():,} at the moment")
            if extra <= 0 and not small.any():
                break

            free = np.flatnonzero(held & (low == 0))
            free = free[np.argsort(size[free], kind="stable")]
            closing = turn >= 6
            if extra > 0:
                # Too many bonds: the smallest ones go. An issuer that loses its only bond
                # is left out altogether, otherwise another of its bonds would come back.
                closing |= extra <= 0.05 * self.max_bonds
                out = free[:extra if closing else int(np.ceil(0.7 * extra))]
                bonds = np.bincount(self.issuer[held], minlength=len(self.issuer_cap))
                alone = self.issuer[out[bonds[self.issuer[out]] == 1]]
                high[np.isin(self.issuer, alone)] = 0.0
            else:
                out = self._raise(low, free[small[free]][::-1], size)
            high[out] = 0.0
            if closing:  # no bond may come in any more, so this ends
                high[~held] = 0.0
            weights = self._solve(low, high)

        if self.nominal:
            return weights
        return self._repair(weights, np.zeros(self.n, bool), weights)

    def _raise(self, low: np.ndarray, candidates: np.ndarray, size: np.ndarray) -> np.ndarray:
        """Raise positions that are at least half their smallest size to that size.

        Only while issuer and money allow it. Returns the bonds to drop instead.
        """
        issuer_room = self.issuer_cap - np.bincount(
            self.issuer, weights=low, minlength=len(self.issuer_cap))
        split = self.ticker >= 0
        ticker_room = self.ticker_cap - np.bincount(
            self.ticker[split], weights=low[split], minlength=len(self.ticker_cap))
        money = 100 - low.sum()
        out = []
        for i in candidates:
            need, issuer, ticker = self.least[i], self.issuer[i], self.ticker[i]
            if (size[i] < 0.5 or need > min(issuer_room[issuer], money)
                    or (ticker >= 0 and need > ticker_room[ticker])):
                out.append(i)
                continue
            low[i] = need
            money -= need
            issuer_room[issuer] -= need
            if ticker >= 0:
                ticker_room[ticker] -= need
        return np.array(out, dtype=int)

    # ----------------------------------------------------------------------
    # Step 2: whole lots
    # ----------------------------------------------------------------------

    def to_lots(self, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Weights and nominals on the lot grid of each bond."""
        # Bonds with large lots first, while all others can still move freely to make up
        # for the rounding. After that the small lots, which hardly matter one by one.
        coarse = self.lot > 0.004
        rounded = self._adjust(weights, coarse)
        rounded = self._repair(weights, coarse, rounded)
        rounded = self._adjust(rounded, ~coarse, frozen=coarse)
        lots = np.round((rounded / self.unit - self.piece) / self.increment)
        nominals = np.where(rounded > ZERO, self.piece + lots * self.increment, 0.0)
        return nominals * self.unit, nominals

    def _repair(self, weights, on_grid, current) -> np.ndarray:
        """If a limit was lost on the way, choose again within the groups concerned."""
        if self._violation(current) <= self.unavoidable + 0.01:
            return current
        optional = np.zeros(self.n, bool)
        for k in np.flatnonzero(self._gaps(current) > ZERO):
            rows = self.bands[k].rows
            rows = rows[self.fits[rows]]
            optional[rows[np.argsort(-self.cap[rows], kind="stable")][:200]] = True
        if not optional.any():
            return current
        # The smallest positions may go, to make room for other bonds
        held = np.flatnonzero(weights > ZERO)
        smallest = np.argsort(weights[held], kind="stable")
        optional[held[smallest[:max(20, len(held) // 20)]]] = True
        other = self._adjust(weights, on_grid, choice=optional)
        return min(current, other, key=self._violation)

    def _adjust(self, weights, on_grid, frozen=None, choice=None, strict=True) -> np.ndarray:
        """Change the weights as little as possible so that all limits hold.

        ``on_grid`` positions sit on their lot grid, ``frozen`` ones do not change,
        bonds in ``choice`` may be bought or left out, all others move freely.
        ``strict``: the issuer limit also holds for shares of the invested amount.
        """
        nothing = np.zeros(self.n, bool)
        frozen = nothing if frozen is None else frozen
        choice = nothing if choice is None else choice
        strict = strict and 100 - weights.sum() <= MOST_CASH
        held = np.flatnonzero((weights > ZERO) | choice)
        now, least, cap = weights[held], self.least[held], self.cap[held]
        fixed, optional = frozen[held], choice[held]
        whole = on_grid[held] & ~fixed
        free = ~whole & ~fixed & ~optional
        lot = np.where(whole, self.lot[held], 1.0) if whole.any() else np.ones(len(held))
        per_bond = self.per_bond[:, held]
        r, picks = len(self.bands), np.flatnonzero(optional)
        p = len(picks)
        columns = _Columns()

        # weight = start + lot * up - down   (optional: least * bought + lot * up)
        start = now.copy()
        grid = whole & ~optional
        start[grid] = least[grid] + lot[grid] * np.maximum(np.floor(
            (now[grid] - least[grid]) / lot[grid] + 1e-6), 0)
        start[optional] = 0.0
        most = np.maximum(cap - np.where(optional, least, start), 0.0) / lot
        most[whole] = np.floor(most[whole] + 1e-9)
        most[grid] = np.minimum(most[grid], 1.0)
        most[fixed] = 0.0
        cost = np.full(len(held), MOVE)
        cost[grid] = MOVE * (2 * start + lot - 2 * now)[grid]  # rounding up instead of down
        cost[optional] = 0.1 * MOVE * lot[optional]

        links = sp.csc_matrix((p + 1 if p else 0, len(held)))
        if p:  # nothing on top of a bond that is not bought
            links = sp.csc_matrix((np.ones(p), (np.arange(p), picks)), shape=(p + 1, len(held)))
        up = columns.add(sp.vstack([per_bond @ sp.diags(lot), links]), cost, most, whole)
        down = columns.add(sp.vstack([-per_bond, links * 0]), MOVE,
                           np.where(free, np.maximum(now - least, 0.0), 0.0))
        if p:
            links = sp.vstack([-sp.diags(most[picks]), sp.csr_matrix(np.ones((1, p)))])
            bought = columns.add(
                sp.vstack([per_bond[:, picks] @ sp.diags(least[picks]), links]),
                -MOVE * now[picks], 1.0, True)  # leaving out a bond held so far counts as a move

        rows = self.rows + links.shape[0]
        k = np.arange(r)
        for sign in (-1.0, 1.0):
            unit = sp.csc_matrix((np.full(r, sign), (1 + k, k)), shape=(rows, r))
            columns.add(unit, self.prices, self.limits)
            columns.add(unit, self.prices * VIOLATION / MISMATCH)
        cash = np.zeros((rows, 1))
        cash[0] = 1.0
        if strict:  # weight / (1 - cash) <= cap is the same as weight + cap * cash <= cap
            cash[self.cap_rows, 0] = self.caps / 100
        columns.add(sp.csc_matrix(cash), CASH, SMALL_CASH)
        columns.add(sp.csc_matrix(cash), UNINVESTED)
        # The solver only takes a relative stopping rule. A constant in the objective that is
        # large compared with the other costs turns it into an absolute one.
        constant = columns.add(sp.csc_matrix((rows, 1)), 10.0, 1.0)
        columns.finish()

        base = per_bond @ start
        slack = MARGIN / 5 if fixed.any() else 0.0  # the first rounding may have used it all
        upper = np.concatenate([[100.0], self.targets, self.caps + slack]) - base
        lower = np.where(np.arange(self.rows) <= r, upper, -np.inf)
        if p:
            upper = np.concatenate([upper, np.zeros(p), [self.max_bonds - (len(held) - p)]])
            lower = np.concatenate([lower, np.full(p + 1, -np.inf)])
        low = np.zeros(columns.size)
        low[constant] = 1.0
        found = milp(
            columns.cost, integrality=columns.whole, bounds=Bounds(low, columns.high),
            constraints=LinearConstraint(columns.matrix, lower, upper),
            options={"time_limit": 15.0, "mip_rel_gap": GOOD_ENOUGH / 10})
        if found.x is None and strict:
            return self._adjust(weights, on_grid, frozen, choice, strict=False)
        result = np.zeros(self.n)
        if found.x is None:  # nothing found in time
            if not p:  # rounding down keeps every cap
                result[held] = start
            return result  # with a choice of bonds: empty, so the caller keeps what it has
        x = np.where(columns.whole > 0, np.round(found.x), found.x)
        value = start + lot * x[up] - x[down]
        if p:
            value[picks] += least[picks] * x[bought]
        value[value < least / 2] = 0.0
        result[held] = value
        return result

    # ----------------------------------------------------------------------
    # Explanations
    # ----------------------------------------------------------------------

    def reasons(self, weights: np.ndarray) -> list[str]:
        """Plain reasons for limits that cannot be met and bonds that cannot be bought."""
        texts = []
        unfit = ~self.fits
        if unfit.any():
            groups = self.buy.loc[unfit, "currency"].value_counts()
            allowed = "the issuer limit or the largest position allows" \
                if self.settings.max_bond_weight else "the issuer limit allows"
            texts.append(
                f"{unfit.sum():,} buyable bonds are too large for this portfolio: their smallest "
                f"possible position is above what {allowed} "
                f"({', '.join(f'{c} {k:,}' for c, k in groups.head(3).items())}).")

        cash = 100 - weights.sum()
        missed = np.flatnonzero(self._gaps(weights) > MARGIN)
        if cash <= MOST_CASH and not len(missed):
            return texts
        if self.unavoidable > 0.01:
            which = "The other buyable bonds" if unfit.any() else "The buyable bonds"
            texts.append(f"{which} cannot meet all limits together, whatever their number.")
        else:
            causes = [f"the maximum of {self.max_bonds:,} bonds"] * (self.max_bonds < self.n)
            causes.append("the minimum amounts and increments" if self.nominal
                          else "the smallest position")
            texts.append(f"All limits could be met without {' and '.join(causes)}.")
        if cash > MOST_CASH:
            return [*texts, self._why_cash(cash)]

        for k in missed:
            band = self.bands[k]
            if band.key in ("duration", "currency_duration"):
                continue
            rows = band.rows[self.fits[band.rows]]
            most = np.minimum(np.bincount(
                self.issuer[rows], weights=self.cap[rows], minlength=len(self.issuer_cap)),
                self.issuer_cap).sum()
            if most < band.target - band.limit:
                texts.append(f"{band.label}: at most {most:.2f}% can be bought within the issuer "
                             f"limit, the index has {band.target:.2f}%.")
            elif len(rows) and self.least[rows].min() > 2 * band.limit:
                texts.append(
                    f"{band.label}: the smallest possible position is {self.least[rows].min():.2f}% "
                    f"of the portfolio, too coarse to match {band.target:.2f}% within the limit.")
        return texts

    def _why_cash(self, cash: float) -> str:
        """Why money is left over, from the most that the bonds could take."""
        limit, largest = self.settings.issuer, self.settings.max_bond_weight
        cap = np.where(self.fits, self.cap, 0.0)
        room = np.minimum(np.bincount(
            self.issuer, weights=cap, minlength=len(self.issuer_cap)), self.issuer_cap)
        by_bond = np.sort(cap)[::-1][:self.max_bonds].sum()
        by_issuer = np.sort(room)[::-1][:self.max_bonds].sum()
        text = f"{cash:.2f}% of the portfolio could not be invested within the limits."
        if largest is not None and by_bond < min(by_issuer, 100):
            text += (f" At a largest position of {largest:g}%, the bonds that can be held take at "
                     f"most {by_bond:.1f}%. Allow more bonds or larger positions.")
        elif limit is not None and by_issuer < 100:
            issuers = min(self.max_bonds, int((room > 0).sum()))
            need = (100 - np.sort(self.issuer_index)[::-1][:issuers].sum()) / issuers
            text += (f" At an issuer limit of {limit:g}%, the {issuers:,} issuers that can be held "
                     f"take at most {by_issuer:.1f}%. It takes a limit of at least "
                     f"{np.ceil(need * 100) / 100:.2f}%, more buyable issuers or more bonds.")
        return text + (
            " The other targets are missed mainly for the same reason. All weights are shares of "
            "the whole portfolio including this cash; as shares of the invested amount alone, "
            "issuers can be above the limit.")
