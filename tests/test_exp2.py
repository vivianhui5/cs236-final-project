import numpy as np

from experiments.exp2 import deviant_utility, is_eps_nash, is_exact_nash
from monoculture import Market


def test_deviant_utility_averages_every_seat():
    m, x, lam = 3, 0.2, 0.6
    market = Market(n=10, k=1, theta_public=1.0, theta_private=[0.5] * m, trials=1_000, seed=5)
    per_trial = deviant_utility(market, x, lam)
    by_seat = []
    for j in range(m):
        lams = [lam] * m
        lams[j] = x
        by_seat.append(market.evaluate(lams).utility[j])
    assert per_trial.shape == (market.trials,)
    assert np.isclose(per_trial.mean(), np.mean(by_seat))


def test_one_firm_has_no_one_to_average_with():
    market = Market(n=5, k=1, theta_public=1.0, theta_private=[0.5], trials=500, seed=1)
    assert np.allclose(deviant_utility(market, 0.3, 0.9), market.trial_outcomes([0.3])[0][:, 0])


def test_best_response_to_itself_is_exact_nash():
    # Regression: rounding left a ~1e-17 "gain" when the best response was lam itself.
    p = {"lam": 0.6364, "br_lam": 0.6364, "deviation_gain": 1e-17, "deviation_gain_se": 0.0}
    assert is_exact_nash(p) and is_eps_nash(p)
    q = {"lam": 0.6340, "br_lam": 0.6364, "deviation_gain": 2e-4, "deviation_gain_se": 1e-4}
    assert not is_exact_nash(q) and not is_eps_nash(q)
