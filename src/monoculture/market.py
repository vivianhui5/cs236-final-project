"""Selection market: m decision makers each hire k of n candidates.

Every decision maker sees the shared public ranking pi_A and its own private
ranking pi_j, and scores candidate i as

    S_j(i; lam_j) = lam_j * pi_A[i] + (1 - lam_j) * pi_j[i]     (lower is better)

so lam_j is the weight on the PUBLIC ranking (lam = 1: follow the public
ranking, lam = 0: follow the private ranking). Ties in S_j are broken uniformly
at random. The pick order is a uniformly random arrangement of the multiset
{1^k, ..., m^k} (e.g. 112212122112 for m = 2, k = 6); on each turn the
decision maker takes its best-scored remaining candidate.

All randomness (rankings, tie-breaks, pick orders) is drawn once at
construction, so different lam profiles are compared on identical draws
(common random numbers).
"""

from dataclasses import dataclass

import numpy as np

from .mallows import sample_mallows
from .values import expected_order_statistics

_SCORE_SCALE = 1_000_000
_MAX_KEY = np.iinfo(np.int64).max


@dataclass
class Outcome:
    lams: tuple
    utility: np.ndarray  # (m,) expected value hired by each decision maker
    utility_se: np.ndarray
    welfare: float  # sum of utilities
    welfare_se: float
    efficiency: float  # welfare / welfare from hiring exactly the true top mk
    overlap: float  # E|true top-ell ∩ hired|, ell = mk
    jaccard: float
    jaccard_se: float


class Market:
    def __init__(
        self,
        n: int,
        k: int,
        phi_public: float,
        phi_private,
        values: str = "uniform",
        trials: int = 10_000,
        seed: int = 0,
        cache_mb: int = 512,
    ):
        phi_private = [float(p) for p in np.atleast_1d(phi_private)]
        self.m = len(phi_private)
        if n < self.m * k:
            raise ValueError(f"need n >= m*k, got n={n}, m={self.m}, k={k}")
        self.n, self.k, self.trials = n, k, trials
        self.phi_public = float(phi_public)
        self.phi_private = phi_private
        self.values = values
        self.ell = self.m * k

        rng = np.random.default_rng(seed)
        self._u_public = rng.random((trials, n))
        self._u_private = rng.random((self.m, trials, n))
        self._tiebreak = rng.permuted(np.tile(np.arange(n), (self.m, trials, 1)), axis=2)
        base = np.repeat(np.arange(self.m), k)
        self.order = rng.permuted(np.tile(base, (trials, 1)), axis=1)

        self.pos_public = sample_mallows(self.phi_public, self._u_public)
        self.pos_private = np.stack(
            [sample_mallows(p, self._u_private[j]) for j, p in enumerate(phi_private)]
        )
        self.ev = expected_order_statistics(values, n)
        self.max_welfare = float(self.ev[: self.ell].sum())

        self._cache: dict = {}
        self._cache_budget = cache_mb * 2**20

    def with_private_phi(self, j: int, phi: float) -> "Market":
        """Copy of this market where decision maker j's private accuracy is `phi`.

        Reuses j's underlying random draws, so the two markets are coupled.
        """
        new = object.__new__(Market)
        new.__dict__.update(self.__dict__)
        new.phi_private = list(self.phi_private)
        new.phi_private[j] = float(phi)
        new.pos_private = self.pos_private.copy()
        new.pos_private[j] = sample_mallows(phi, self._u_private[j])
        new._cache = {}
        return new

    # ------------------------------------------------------------------ core

    def _keys(self, j: int, lam: float) -> np.ndarray:
        """Integer sort keys for decision maker j: blended score, then random tie-break."""
        cache_key = (j, round(float(lam), 9))
        if cache_key in self._cache:
            return self._cache[cache_key]
        score = lam * self.pos_public + (1.0 - lam) * self.pos_private[j]
        keys = np.rint(score * _SCORE_SCALE).astype(np.int64) * self.n + self._tiebreak[j]
        if keys.nbytes <= self._cache_budget:
            self._cache[cache_key] = keys
            self._cache_budget -= keys.nbytes
        return keys

    def hire(self, lams) -> np.ndarray:
        """Run the selection mechanism. Returns picks (T, mk): candidate index per turn.

        The decision maker for turn t in trial s is self.order[s, t].
        """
        lams = self._check_lams(lams)
        keys = np.stack([self._keys(j, lam) for j, lam in enumerate(lams)])
        T = self.trials
        rows = np.arange(T)
        taken = np.zeros((T, self.n), dtype=bool)
        picks = np.empty((T, self.ell), dtype=np.int64)
        for t in range(self.ell):
            k_t = np.where(taken, _MAX_KEY, keys[self.order[:, t], rows])
            c = k_t.argmin(axis=1)
            taken[rows, c] = True
            picks[:, t] = c
        return picks

    def evaluate(self, lams) -> Outcome:
        lams = self._check_lams(lams)
        picks = self.hire(lams)
        vals = self.ev[picks]
        per_dm = np.stack([(vals * (self.order == j)).sum(axis=1) for j in range(self.m)], axis=1)
        welfare = per_dm.sum(axis=1)
        overlap = (picks < self.ell).sum(axis=1)
        jac = overlap / (2 * self.ell - overlap)
        sqrt_t = np.sqrt(self.trials)
        return Outcome(
            lams=tuple(lams),
            utility=per_dm.mean(axis=0),
            utility_se=per_dm.std(axis=0, ddof=1) / sqrt_t,
            welfare=float(welfare.mean()),
            welfare_se=float(welfare.std(ddof=1) / sqrt_t),
            efficiency=float(welfare.mean() / self.max_welfare),
            overlap=float(overlap.mean()),
            jaccard=float(jac.mean()),
            jaccard_se=float(jac.std(ddof=1) / sqrt_t),
        )

    def public_baseline(self) -> dict:
        """Recovery of the true top-ell using only the top-ell of the public ranking."""
        overlap = (self.pos_public[:, : self.ell] < self.ell).sum(axis=1)
        jac = overlap / (2 * self.ell - overlap)
        return {
            "overlap": float(overlap.mean()),
            "jaccard": float(jac.mean()),
            "jaccard_se": float(jac.std(ddof=1) / np.sqrt(self.trials)),
        }

    def _check_lams(self, lams) -> list:
        lams = [float(x) for x in np.atleast_1d(lams)]
        if len(lams) == 1 and self.m > 1:
            lams = lams * self.m
        if len(lams) != self.m:
            raise ValueError(f"expected {self.m} weights, got {len(lams)}")
        if any(not 0.0 <= x <= 1.0 for x in lams):
            raise ValueError(f"weights must be in [0, 1], got {lams}")
        return lams
