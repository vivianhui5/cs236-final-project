# S_j(i) = lam_j * pi_A[i] + (1 - lam_j) * pi_j[i], lower better.
# lam is the weight on the public ranking. Ties broken at random.
# Pick order: random shuffle of k copies of each firm (e.g. 112212122112).
# Rankings, tie-breaks, and the pick order are drawn once.

from dataclasses import dataclass

import numpy as np

from .mallows import sample_mallows
from .rum import sample_rum
from .values import distribution_scale, expected_order_statistics

_SCORE_SCALE = 1_000_000
_MAX_KEY = np.iinfo(np.int64).max


@dataclass
class Outcome:
    lams: tuple
    utility: np.ndarray
    utility_se: np.ndarray
    welfare: float
    welfare_se: float
    efficiency: float  # welfare / value of the true top mk
    overlap: float  # |true top-mk ∩ hired|
    jaccard: float
    jaccard_se: float


class Market:
    def __init__(
        self,
        n,
        k,
        theta_public,
        theta_private,
        values="gaussian",
        trials=10_000,
        seed=0,
        cache_mb=512,
        resample_values=False,
        ranking="mallows",
    ):
        theta_private = [float(t) for t in np.atleast_1d(theta_private)]
        self.m = len(theta_private)
        if n < self.m * k:
            raise ValueError(f"need n >= m*k, got n={n}, m={self.m}, k={k}")
        if ranking not in ("mallows", "rum"):
            raise ValueError(f"ranking must be mallows or rum, got {ranking!r}")
        self.n, self.k, self.trials = n, k, trials
        self.theta_public = float(theta_public)
        self.theta_private = theta_private
        self.values = values
        self.ranking = ranking
        self.ell = self.m * k
        self._cache_mb = cache_mb

        rng = np.random.default_rng(seed)
        # Mallows stores the insertion uniforms. RUM stores standard normal noise.
        # Either way the next draws (tie-break, pick order, resampled skills) follow.
        draw = rng.standard_normal if ranking == "rum" else rng.random
        self._u_public = draw((trials, n))
        self._u_private = draw((self.m, trials, n))
        self._tiebreak = rng.permuted(np.tile(np.arange(n), (self.m, trials, 1)), axis=2)
        base = np.repeat(np.arange(self.m), k)
        self.order = rng.permuted(np.tile(base, (trials, 1)), axis=1)

        # Columns of trial_values are true ranks for that trial (0 = best). None means
        # use the expected skill of each rank instead of a fresh draw.
        self.trial_values = None
        if resample_values:
            if values != "gaussian":
                raise ValueError("resample_values only supports gaussian skills")
            raw = rng.standard_normal((trials, n))
            self.trial_values = -np.sort(-raw, axis=1)
            self.ev = self.trial_values.mean(axis=0)
            self.max_welfare = float(self.trial_values[:, : self.ell].sum(axis=1).mean())
            self._latent = self.trial_values
        else:
            self.ev = expected_order_statistics(values, n)
            self.max_welfare = float(self.ev[: self.ell].sum())
            self._latent = self.ev
        self._scale = distribution_scale(values) if ranking == "rum" else None

        self.pos_public = self._sample_positions(self.theta_public, self._u_public)
        self.pos_private = np.stack(
            [self._sample_positions(t, self._u_private[j]) for j, t in enumerate(theta_private)]
        )

        self._cache = {}
        self._cache_budget = cache_mb * 2**20

    def _sample_positions(self, theta, noise):
        if self.ranking == "mallows":
            return sample_mallows(theta, noise)
        return sample_rum(theta, noise, self._latent, self._scale)

    def with_private_theta(self, j, theta):
        # Same draws, firm j's private ranking regenerated at `theta`.
        new = object.__new__(Market)
        new.__dict__.update(self.__dict__)
        new.theta_private = list(self.theta_private)
        new.theta_private[j] = float(theta)
        new.pos_private = self.pos_private.copy()
        new.pos_private[j] = new._sample_positions(theta, self._u_private[j])
        new._cache = {}
        new._cache_budget = self._cache_mb * 2**20
        return new

    def _keys(self, j, lam):
        cache_key = (j, round(float(lam), 9))
        if cache_key in self._cache:
            return self._cache[cache_key]
        score = lam * self.pos_public + (1.0 - lam) * self.pos_private[j]
        # score, then a random tie-break in 0..n-1
        keys = np.rint(score * _SCORE_SCALE).astype(np.int64) * self.n + self._tiebreak[j]
        if keys.nbytes <= self._cache_budget:
            self._cache[cache_key] = keys
            self._cache_budget -= keys.nbytes
        return keys

    def hire(self, lams):
        # picks[t, turn] = candidate taken. Firm for that turn is order[t, turn].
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

    def evaluate(self, lams):
        lams = self._check_lams(lams)
        picks = self.hire(lams)
        if self.trial_values is None:
            vals = self.ev[picks]
        else:
            vals = self.trial_values[np.arange(self.trials)[:, None], picks]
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

    def public_baseline(self):
        # Top mk of the public ranking vs the true top mk.
        overlap = (self.pos_public[:, : self.ell] < self.ell).sum(axis=1)
        jac = overlap / (2 * self.ell - overlap)
        return {
            "overlap": float(overlap.mean()),
            "jaccard": float(jac.mean()),
            "jaccard_se": float(jac.std(ddof=1) / np.sqrt(self.trials)),
        }

    def _check_lams(self, lams):
        lams = [float(x) for x in np.atleast_1d(lams)]
        if len(lams) == 1 and self.m > 1:
            lams = lams * self.m
        if len(lams) != self.m:
            raise ValueError(f"expected {self.m} weights, got {len(lams)}")
        if any(not 0.0 <= x <= 1.0 for x in lams):
            raise ValueError(f"weights must be in [0, 1], got {lams}")
        return lams
