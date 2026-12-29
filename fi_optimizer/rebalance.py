"""Finds the trades that bring the portfolio held now back in line with the index.

The limits are the same as in ``optimizer``. The difference is that every trade has a price:

1. ``choose`` solves the linear program several times. Trades that came out small become more
   expensive for the next time, so that a few trades of a sensible size are left instead of
   hundreds of tiny ones. If too many bonds would be held, the smallest positions are closed.
2. ``to_trades`` settles which of these trades are made and how large they are, with an integer
   program: at least the minimum amount and the smallest trade, in whole increments, and nothing
   too small left over. A position can always be sold completely.

The issuer limit, the maximum number of bonds and the money available are never exceeded. The
maximum turnover comes next: it is only exceeded if these three, or bonds that have to be sold,
leave no other way. All other limits are met as far as that allows.

The target portfolio is the current portfolio plus the trades. Weights are in percent of its value
at the prices of the new files, including the cash to invest or without the cash to pay out.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog

from .data import DataError, Universe
from .optimizer import CASH, COARSE, SMALL_CASH, ZERO, Progress, Result, _Columns, _Model
from .settings import Settings

# Costs, as in ``optimizer`` per 1% of weight
TRADE = 5.0            # buying or selling: a deviation is worth 10, so it is still removed
EACH = 0.05            # every single trade, as much as trading 0.01%
TURNOVER = 100_000.0   # turnover beyond its limit

ROUNDS = 6             # of the linear program
SMALL_TRADE = 0.002    # below this size all trades cost the same per 1%
CLEAR = 3.0            # a trade this many times as large as the smallest one is made anyway
MANY = 300             # yes or no questions that the integer program answers in a short time
NEW_BOND = 0.1         # a new position counts this much when the smallest ones are left out

NOTHING_LEFT = ("After the trades no bond would be left: all bonds held have to be sold, and no "
                "other bond can be bought within the limits.")


def find_trades(universe: Universe, settings: Settings,
                progress: Progress | None = None) -> Result:
    """The target portfolio and, in ``Result.trades``, the way to get there."""
    start = time.perf_counter()
    report = progress or (lambda share, text: None)
    report(0.02, "Setting up the problem")
    stays = (universe.bonds["current"] > 0) & (universe.bonds["must_sell"] == "")
    if not (stays | universe.bonds["can_buy"]).any():
        raise DataError(NOTHING_LEFT)
    model = _Trades(universe, settings, stays)
    weights = model.choose(report)
    report(0.4, "Choosing the trades")
    weights = model.to_trades(weights, report)
    report(1.0, "Done")

    bonds = universe.bonds
    everything = pd.concat([
        model.bonds.assign(weight=weights),
        bonds[bonds["must_sell"] != ""].assign(weight=0.0)], ignore_index=True)
    everything["trade"] = everything["weight"] - everything["current"]
    if model.nominal:
        everything = _nominals(everything, model.value)
    traded = everything["trade"].abs() > ZERO
    everything.loc[~traded, "trade"] = 0.0
    everything.loc[~traded, "weight"] = everything["current"]
    held = everything[everything["weight"] > ZERO]
    if held.empty:
        raise DataError(NOTHING_LEFT)
    trades = everything[traded].copy()
    trades["kind"] = np.select(
        [trades["current"] <= ZERO, trades["weight"] <= ZERO, trades["trade"] > 0],
        ["New", "Sell all", "Increase"], "Reduce")
    order = np.lexsort([-trades["trade"].abs(), trades["trade"] > 0])  # sales first, large first
    return Result(
        holdings=held.sort_values("weight", ascending=False, kind="stable", ignore_index=True),
        nominal=model.nominal, cash=100 - float(held["weight"].sum()),
        reasons=model.reasons(weights), seconds=time.perf_counter() - start,
        trades=trades.iloc[order].reset_index(drop=True))


def _nominals(bonds: pd.DataFrame, value: float) -> pd.DataFrame:
    """Trades as nominals: the minimum amount plus whole increments, or all of a position."""
    size = bonds["trade"].abs() * value / 100 / bonds["price"]
    lots = np.round((size - bonds["min_amount"]) / bonds["increment"])
    traded = np.sign(bonds["trade"]) * (bonds["min_amount"] + lots * bonds["increment"])
    traded = traded.where(bonds["trade"].abs() > ZERO, 0.0)
    traded = traded.where((bonds["weight"] > ZERO) | (bonds["current"] <= ZERO),
                          -bonds["current_nominal"])
    out = bonds.assign(trade_nominal=traded, nominal=bonds["current_nominal"] + traded)
    out["value"] = out["nominal"] * out["price"]
    out["trade_value"] = out["trade_nominal"] * out["price"]
    out["trade"] = out["trade_value"] * 100 / value
    out["weight"] = out["value"] * 100 / value
    return out


class _Trades(_Model):
    # Bringing back an overweight takes two trades, avoiding a new one costs nothing. With this
    # factor new overweights are spread over many issuers, and old ones below the limit may stay.
    SPREAD = 10.0

    def __init__(self, universe: Universe, settings: Settings, stays: pd.Series) -> None:
        """``stays`` marks the bonds held that need not be sold."""
        every, current = universe.bonds, universe.current
        self.value = current.value
        super().__init__(universe, settings, current.value if current.nominal else None,
                         every["can_buy"] | stays)
        self.now = now = self.bonds["current"].to_numpy(float)
        self.max_bonds = settings.max_bonds or self.n
        self.forced = float(every.loc[every["must_sell"] != "", "current"].sum())
        self.most = np.inf if settings.turnover is None else 2 * settings.turnover - self.forced

        # Smallest purchase, and smallest sale that leaves something. A bond without a known lot
        # size can only be kept or sold completely.
        self.least = np.where(np.isfinite(self.least), self.least, np.inf)
        room = np.where(self.bonds["can_buy"], self.cap - now, 0.0)
        self.room = np.where(room >= self.least, room, 0.0)
        self.high = np.where(self.room > 0, self.cap, np.minimum(now, self.cap))
        with np.errstate(invalid="ignore"):
            cut = self._on_grid(np.maximum(self.least, now - self.cap))
        self.cut = np.where(now - cut >= self.least, cut, np.inf)

    def _bond_columns(self) -> tuple:
        """Purchases and sales instead of weights."""
        return (self.per_bond, TRADE), (-self.per_bond, TRADE)

    def _violation(self, weights: np.ndarray) -> float:
        beyond = np.abs(weights - self.now).sum() - self.most
        return super()._violation(weights) + TURNOVER * max(beyond - 1e-6, 0.0)

    # ----------------------------------------------------------------------
    # Step 1: which bonds to trade, and roughly how much
    # ----------------------------------------------------------------------

    def choose(self, report: Progress = lambda share, text: None) -> np.ndarray:
        """Weights with at most ``max_bonds`` positions after a small number of trades."""
        high, cost = self.high.copy(), np.full(self.n, TRADE)
        weights = self._solve(high, cost, np.inf)
        self.unavoidable = self.possible = super()._violation(weights)
        if np.isfinite(self.most):
            weights = self._solve(high, cost, self.most)
            self.possible = self._violation(weights)
        self.rounds = []
        for turn in range(1, 100):
            held = weights > ZERO
            extra = int(held.sum()) - self.max_bonds
            report(min(0.05 + turn * 0.05, 0.38), f"Finding the trades, round {turn}")
            if extra > 0:
                # The smallest positions go. Leaving out a new one saves a trade, closing one that
                # is held costs a trade.
                size = np.where(self.now > 0, 1.0, NEW_BOND) * weights
                smallest = np.flatnonzero(held)[np.argsort(size[held], kind="stable")]
                few = extra <= 0.05 * self.max_bonds
                high[smallest[:extra if few else int(np.ceil(0.7 * extra))]] = 0.0
                if turn >= 3:  # no other bond may come in any more, so this ends
                    high[~held] = 0.0
            elif turn >= ROUNDS:
                break
            cost = TRADE + EACH / np.maximum(np.abs(weights - self.now), SMALL_TRADE)
            weights = self._solve(high, cost, self.most)
            self.rounds.append(weights)
        self.closed = (high <= 0) & (self.now > 0)
        return weights

    def _solve(self, high: np.ndarray, cost: np.ndarray, most: float) -> np.ndarray:
        """The best weights up to ``high`` with trades of at most ``most`` in total."""
        n, now, program = self.n, self.now, self.program
        upper = np.concatenate([np.maximum(high - now, 0.0), now, program.high[2 * n:], [np.inf]])
        lower = np.zeros(len(upper))
        lower[n:2 * n] = np.maximum(now - high, 0.0)
        price = np.concatenate([cost, cost, program.cost[2 * n:], [TURNOVER]])
        use, limit = upper > 0, {}
        if np.isfinite(most):
            traded = np.concatenate([np.ones(2 * n), np.zeros(len(upper) - 2 * n - 1), [-1.0]])
            limit = {"A_ub": sp.csr_matrix(traded[use]), "b_ub": [most]}
        matrix = sp.hstack([program.matrix, sp.csc_matrix((self.rows, 1))], format="csc")
        found = linprog(
            price[use], A_eq=matrix[:, use], b_eq=self.right - self.per_bond @ now,
            bounds=np.column_stack([lower[use], upper[use]]), method="highs-ds", **limit)
        if not found.success:
            raise RuntimeError(f"The solver stopped without a result: {found.message}")
        x = np.zeros(len(upper))
        x[use] = found.x
        return now + x[:n] - x[n:2 * n]

    # ----------------------------------------------------------------------
    # Step 2: the final trades
    # ----------------------------------------------------------------------

    def to_trades(self, weights: np.ndarray, report: Progress) -> np.ndarray:
        """Trades that are possible: large enough, in whole increments, nothing tiny left."""
        moves = np.array([w - self.now for w in self.rounds[-4:]])
        if np.count_nonzero(np.abs(moves[-1]) > ZERO) > MANY:
            moves = moves[-1:]  # enough to choose from
        buy, sell = (moves > ZERO).any(axis=0), (moves < -ZERO).any(axis=0)
        done = self._decide(weights, buy, sell)
        for exchange in (False, True):
            if self._violation(done) <= self.possible + 0.01:
                break
            # A limit was lost: allow more trades in the groups concerned. If purchases or sales
            # alone do not help, one bond may have to be exchanged for another of the same group.
            before = np.count_nonzero(buy) + np.count_nonzero(sell)
            off = self.per_bond[self.band_rows] @ done - self.targets
            for k in np.flatnonzero(self._gaps(done) > ZERO):
                rows = self.bands[k].rows
                rows = rows[np.argsort(self.least[rows], kind="stable")]
                if exchange or off[k] < 0:
                    buy[rows[self.room[rows] > 0][:150]] = True
                if exchange or off[k] > 0:
                    sell[rows[self.now[rows] > 0][:150]] = True
            if np.count_nonzero(buy) + np.count_nonzero(sell) > before:
                done = min(done, self._decide(weights, buy, sell), key=self._violation)
        if self.nominal:
            report(0.85, "Rounding to minimum amounts and increments")
            done = self._decide(done, done > self.now + ZERO, done < self.now - ZERO, last=True)
        return done

    def _decide(self, weights, buy, sell, last=False, certain=True) -> np.ndarray:
        """The best of these purchases and sales, near ``weights``.

        Large lots are whole numbers here. Small ones follow in a ``last`` step, in which every
        trade stays and only its size is rounded up or down.
        """
        # Every possible trade: a bond, the smallest change of its weight, and lots on top of it
        move = weights - self.now
        buys = np.flatnonzero(buy & (self.room > 0))
        cuts = np.flatnonzero((sell | (self.now > self.cap)) & np.isfinite(self.cut)
                              & ~(last & (weights <= ZERO)))
        ends = np.flatnonzero((sell | self.closed | (self.now > self.cap)) & (self.now > 0)
                              & ~(last & (weights > ZERO)))
        bond = np.concatenate([buys, cuts, ends])
        kind = np.repeat([1, -1, 0], [len(buys), len(cuts), len(ends)])
        first = np.concatenate([self.least[buys], -self.cut[cuts], -self.now[ends]])
        lot = self.lot[bond] if self.nominal else np.ones(len(bond))
        most = np.concatenate([
            self.room[buys] - self.least[buys],
            self.now[cuts] - self.cut[cuts] - self.least[cuts], np.zeros(len(ends))])
        whole = (lot > COARSE) | last if self.nominal else np.zeros(len(bond), bool)

        with np.errstate(invalid="ignore"):  # lots on top: possible, and as in ``weights``
            most, wanted = (np.where(kind == 0, 0.0, np.maximum(size / lot, 0.0)) for size in (
                most, np.abs(move[bond]) - np.abs(first)))
        most = np.where(whole, np.floor(most + 1e-9), most)
        down, up = np.floor(wanted + 1e-6), np.ceil(wanted - 1e-6)

        # What is certain already: trades far above the smallest size, sales of a part because the
        # position is too large, and all trades in the last step
        left, least = weights[bond], self.least[bond]
        share = np.abs(move[bond]) / np.where(kind == 0, least, np.abs(first))
        agreed = np.where(kind == 0, left <= ZERO, (np.sign(move[bond]) == kind)
                          & (left > ZERO) & ((kind > 0) | (np.where(whole, up, wanted) <= most)))
        sure = agreed & (last | (share >= CLEAR) | ((kind < 0) & (self.now > self.cap)[bond]))
        if np.count_nonzero(~sure) > MANY:  # too many open questions for the solver
            sure |= agreed & ((share >= 1) | ((kind == 0) & self.closed[bond]))
        if not certain:
            sure[:] = False
        near = sure & whole  # only rounded up or down
        few = np.where(near, np.minimum(down, most), 0.0)
        most = np.where(near, np.minimum(up, most), most)

        # Rows: the limits, then "lots only with the trade", "one trade per bond", the number of
        # bonds and the turnover
        count, (at, place) = len(bond), np.unique(bond, return_inverse=True)
        every = np.arange(count)
        per_bond, step = self.per_bond[:, bond], np.where(kind == 0, 0.0, kind * lot)
        opened = ((kind == 1) & (self.now[bond] <= 0)).astype(float) - (kind == 0)
        columns = _Columns()
        yes = columns.add(sp.vstack([
            per_bond @ sp.diags(first), sp.diags(-most),
            sp.csc_matrix((np.ones(count), (place, every)), shape=(len(at), count)),
            sp.csc_matrix(np.vstack([opened, np.abs(first)]))]),
            TRADE * np.abs(first) + EACH, 1.0, True)
        top = columns.add(sp.vstack([
            per_bond @ sp.diags(step), sp.identity(count), sp.csc_matrix((len(at) + 1, count)),
            sp.csc_matrix(np.abs(step))]), TRADE * np.abs(step), most, whole)

        # Deviations and issuer steps as in the linear program. Money left over is cheap up to a
        # small amount, because lots cannot use up everything.
        n, program, more = self.n, self.program, count + len(at) + 2
        rows = np.zeros(self.rows, bool)
        rows[:self.band_rows.stop] = True
        rows[per_bond.indices] = True
        touched = np.asarray(abs(program.matrix[rows]).sum(axis=0)).ravel() > 0
        use = 2 * n + np.flatnonzero((program.high > 0)[2 * n:] & touched[2 * n:])

        def below(matrix):
            return sp.vstack([matrix, sp.csc_matrix((more, matrix.shape[1]))])

        others = columns.add(below(program.matrix[:, use]), program.cost[use], program.high[use])
        columns.add(sp.csc_matrix(([1.0], ([0], [0])), shape=(self.rows + more, 1)),
                    CASH, SMALL_CASH)
        extra = columns.add(sp.csc_matrix(([-1.0], ([self.rows + more - 1], [0])),
                                          shape=(self.rows + more, 1)), TURNOVER)
        beyond = np.r_[others.start + np.flatnonzero(np.isin(use, self.beyond)), extra]
        # A constant turns the relative stopping rule of the solver into an absolute one.
        constant = columns.add(sp.csc_matrix((self.rows + more, 1)), 10.0, 1.0)
        columns.finish()

        low = np.zeros(columns.size)
        low[yes], low[top], low[constant] = sure, few, 1.0
        have = (self.right - self.per_bond @ self.now)[rows]
        upper = np.concatenate([
            have, np.zeros(count), np.ones(len(at)),
            [self.max_bonds - np.count_nonzero(self.now > 0), min(self.most, 1e6)]])
        lower = np.concatenate([
            have, np.full(count, -np.inf), np.where(self.now[at] > self.cap[at], 1.0, 0.0),
            [-np.inf, -np.inf]])
        keep, x = np.concatenate([rows, np.ones(more, bool)]), None
        # The maximum turnover comes before the other limits: first without going beyond it
        strict = np.abs(move).sum() <= self.most + 1e-6 < np.inf
        for highest in (0.0, np.inf) if strict else (np.inf,):
            if x is None:
                columns.high[extra] = highest
                x = self._whole_numbers(columns, low, columns.matrix.tocsr()[keep], lower, upper,
                                        beyond, 10.0, 0.01)
        if x is None:
            return self._decide(weights, buy, sell, last, certain=False) if certain \
                else self._by_hand(weights)
        result = self.now + np.bincount(bond, weights=first * x[yes] + step * x[top], minlength=n)
        result[ends[x[yes][kind == 0] > 0.5]] = 0.0
        return result

    def _by_hand(self, weights: np.ndarray) -> np.ndarray:
        """Purchases rounded down, sales rounded up: keeps all that must never be exceeded."""
        move, result = weights - self.now, self.now.copy()
        up = down = np.abs(move)
        if self.nominal:
            up = self._on_grid(up)
            down = np.where(up > down + ZERO, up - self.lot, up)
        buy = (move > ZERO) & (down >= self.least - ZERO)
        result[buy] += down[buy]
        sell = move < -ZERO
        up = np.maximum(up, self.cut)
        result[sell] = np.where(self.now - up >= self.least, self.now - up, 0.0)[sell]
        return result

    # ----------------------------------------------------------------------
    # Explanations
    # ----------------------------------------------------------------------

    def reasons(self, weights: np.ndarray) -> list[str]:
        texts = super().reasons(weights)
        if np.abs(weights - self.now).sum() <= self.most + ZERO:
            return texts
        issuers = np.bincount(self.issuer, weights=self.now, minlength=len(self.issuer_cap))
        above = max(np.maximum(issuers - self.issuer_cap, 0.0).sum(),
                    np.maximum(self.now - self.cap, 0.0).sum())
        causes = [
            f"{text} ({share:.2f}% of the portfolio)" for text, share in (
                ("bonds that cannot stay", self.forced),
                ("issuers or positions above their limit", above),
                ("the cash to pay out", self.now.sum() + self.forced - 100)) if share > 0.005]
        if np.count_nonzero(self.now > 0) > self.max_bonds:
            causes.append(f"more bonds than the maximum of {self.max_bonds:,}")
        return [f"The maximum turnover of {self.settings.turnover:g}% is exceeded, because some "
                f"trades cannot be avoided: {', '.join(causes) or 'whole lots'}.", *texts]

    def _too_large(self) -> np.ndarray:
        return super()._too_large() & self.bonds["can_buy"].to_numpy() & (self.now <= 0)

    def _smallest(self, rows: np.ndarray) -> tuple[str, float]:
        everything = np.where(self.now > 0, self.now, np.inf)  # selling all is always possible
        return "trade", float(np.minimum(self.least, everything)[rows].min())

    def _causes(self, held: int) -> str:
        if self.unavoidable > 0.01:
            return "The bonds held and the buyable bonds cannot meet all limits together, " \
                   "whatever is traded."
        if self.possible > self.unavoidable + 0.01:
            return "All limits could be met with a higher turnover than the maximum of " \
                   f"{self.settings.turnover:g}%."
        return super()._causes(held)

    def _why_cash(self, cash: float) -> str:
        if self.possible > self.unavoidable + 0.01:
            return f"{cash:.2f}% of the portfolio could not be invested within the maximum " \
                   "turnover."
        return super()._why_cash(cash)
