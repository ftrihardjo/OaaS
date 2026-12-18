import numpy as np
import pytest

from src.engine.censoring import censor, stockout_flags


def test_flags_from_on_hand():
    np.testing.assert_array_equal(stockout_flags([3, 0, 2, 0]), [False, True, False, True])


def test_impute_fills_with_in_stock_mean():
    s = np.array([5, 0, 6, 0, 7, 6, 5, 0, 6, 7], float)
    f = np.array([0, 1, 0, 1, 0, 0, 0, 1, 0, 0], bool)
    c, m = censor(s, f, "impute")
    assert c[f].tolist() == [6.0, 6.0, 6.0] and np.array_equal(m, f)
    np.testing.assert_array_equal(c[~f], s[~f])


def test_exclude_nans_censored_days():
    s = np.array([5, 0, 6], float)
    f = np.array([0, 1, 0], bool)
    c, m = censor(s, f, "exclude")
    assert np.isnan(c[1]) and m[1] and not np.isnan(c[0])


def test_weekday_impute_and_all_stockout_fallback():
    s = np.array([5, 0, 6, 0, 7, 6, 5], float)
    f = stockout_flags([1, 0, 1, 0, 1, 1, 1])
    c, _ = censor(s, f, "impute", weekday=np.arange(7) % 7)
    assert c.shape == s.shape
    np.testing.assert_array_equal(censor(np.zeros(3), np.ones(3, bool))[0], np.zeros(3))


def test_misaligned_and_bad_method_raise():
    with pytest.raises(ValueError):
        censor(np.zeros(3), np.ones(2, bool))
    with pytest.raises(ValueError):
        censor(np.zeros(3), np.zeros(3, bool), method="nope")
