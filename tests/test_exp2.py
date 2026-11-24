import numpy as np

from experiments.exp2 import deviant_utility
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
