"""The subject-wise split is what makes the test score a cross-subject estimate."""
from eeg_mi.config import config


def test_subject_sets_are_disjoint():
    train, val, test = map(set, (config.TRAIN_SUBJECTS, config.VALID_SUBJECTS,
                                 config.TEST_SUBJECTS))
    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)


def test_split_covers_all_109_subjects():
    subjects = config.TRAIN_SUBJECTS + config.VALID_SUBJECTS + config.TEST_SUBJECTS
    assert sorted(subjects) == list(range(1, 110))
    assert (len(config.TRAIN_SUBJECTS), len(config.VALID_SUBJECTS),
            len(config.TEST_SUBJECTS)) == (80, 15, 14)


def test_runs_are_left_right_fist_runs():
    assert set(config.EXECUTION_RUNS).isdisjoint(config.IMAGERY_RUNS)
    assert set(config.EXECUTION_RUNS) | set(config.IMAGERY_RUNS) == {3, 4, 7, 8, 11, 12}


def test_epoch_length():
    assert config.n_samples() == 641  # 0-4 s at 160 Hz, both ends included
