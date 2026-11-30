"""The held-out part of studies/ideas/quick.py (D306): nothing that belongs together is on both sides."""

import pandas as pd
import numpy as np
import pytest

from studies.ideas import quick


def make_table():
    """20 bearings x 2 captures x 3 windows; class = bearing parity."""
    g = np.repeat(np.arange(20), 6)
    return pd.DataFrame({"run_id": [f"r{i}" for i in g], "capture_id": np.tile([0, 0, 0, 1, 1, 1], 20),
                         "group": [f"b{i}" for i in g], "label": g % 2})


def config(**parts):
    return {"holdout": {"folds": 5, "seed": 0}, **parts}


@pytest.mark.parametrize("grouped", [True, False])  # by bearing, by capture
def test_units_on_one_side(grouped):
    t = make_table()
    cfg = config(evaluation={"cv_groups": grouped})
    fit, val = quick.split_holdout(t, t.label.to_numpy(), cfg)
    units = quick.holdout_units(t, cfg)
    assert not set(units[fit]) & set(units[val])
    assert len(val) == 24  # 20 %
    assert sorted([*fit, *val]) == list(range(len(t)))


def test_random_windows_split_per_window():
    t = make_table()
    fit, val = quick.split_holdout(t, t.label.to_numpy(), config(evaluation={}, split={"random_windows": {}}))
    assert len(fit) == 96 and len(val) == 24


def test_missing_class_stops():
    t = make_table()
    t.loc[t.group == "b0", "label"] = 2  # a class with a single bearing
    with pytest.raises(ValueError, match="lacks a class"):
        quick.split_holdout(t, t.label.to_numpy(), config(evaluation={"cv_groups": True}))


def test_missing_group_stops():
    t = make_table()
    t.loc[0, "group"] = None
    with pytest.raises(ValueError, match="no group"):
        quick.holdout_units(t, config(evaluation={"cv_groups": True}))


def test_pretrain_only_shares_nothing_with_validation():
    t = make_table()
    keep = quick.pretrain_only_rows(t, t[t.group == "b3"], config(evaluation={"cv_groups": True}))
    assert (keep == (t.group != "b3").to_numpy()).all()


@pytest.mark.parametrize("extra", [{"task": "regression"}, {"split": {"protocol": "x"}}])
def test_unsupported_settings_stop(extra):
    with pytest.raises(ValueError, match="does not support"):
        quick.check_supported({"evaluation": {}, **extra})
