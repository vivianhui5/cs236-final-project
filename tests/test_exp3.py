from experiments.exp3 import should_move


def test_exact_phase_moves_on_any_real_gain():
    assert should_move(0.9, 0.8, 1.0005, 1.0, gain_se=0.01, phase="exact")


def test_rounding_and_staying_put_are_not_moves():
    assert not should_move(0.9, 0.8, 1.0 + 1e-17, 1.0, gain_se=0.0, phase="exact")
    assert not should_move(0.8, 0.8, 1.5, 1.0, gain_se=0.0, phase="exact")


def test_epsilon_phase_needs_more_than_one_se():
    assert not should_move(0.9, 0.8, 1.0005, 1.0, gain_se=0.001, phase="epsilon")
    assert should_move(0.9, 0.8, 1.002, 1.0, gain_se=0.001, phase="epsilon")
