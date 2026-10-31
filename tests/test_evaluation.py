from eeg_mi.evaluation import chance_threshold


def test_chance_threshold_for_a_typical_subject():
    # 90 trials: 54 correct (60%) is the smallest count with one-sided binomial p < 0.05.
    assert chance_threshold(90) == 0.6


def test_chance_threshold_decreases_with_more_trials():
    assert chance_threshold(1000) < chance_threshold(90) < chance_threshold(20)
