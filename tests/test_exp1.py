import numpy as np

from experiments.exp1 import symmetric_game
from monoculture import Market, lam_actions


def test_symmetric_game_averages_the_two_seats():
    n = 6
    market = Market(n=n, k=1, theta_public=1.0, theta_private=[0.5, 0.5], trials=2_000, seed=3)
    acts = lam_actions(n)[::7]
    s = symmetric_game(market, acts)
    for i, a in enumerate(acts):
        for j, b in enumerate(acts):
            ab, ba = market.evaluate([a, b]), market.evaluate([b, a])
            assert np.isclose(s["U"][i, j], (ab.utility[0] + ba.utility[1]) / 2)
            assert np.isclose(s["W"][i, j], (ab.welfare + ba.welfare) / 2)
            assert np.isclose(s["R"][i, j], (ab.recall + ba.recall) / 2)
    assert np.allclose(s["W"], s["W"].T)
    assert (s["gain"] >= 0).all()
    assert np.allclose(s["gain"].min(axis=0), 0)
    best = s["U"].argmax(axis=0)
    assert np.allclose(s["gain_se"][best, np.arange(len(acts))], 0)
