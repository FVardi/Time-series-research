"""Checks of the relative film-thickness label for Herning (harness/film.py, D309)."""

import json

import numpy as np
import pytest

from harness import film
from harness.labels import herning, herning_film, herning_film_log
from tests.test_herning_kappa import telemetry_rows


def with_run(rows, lubricant="Keratech 22", load_g=60000):
    """The kappa test's captures plus the run columns that windows.select joins on."""
    rows = rows.copy()
    rows["run_lubricant"] = lubricant
    rows["run_extras"] = json.dumps({"test_parameters": {"expected_load_g": load_g}})
    return rows


def test_one_at_the_reference():
    r = film.REFERENCE
    assert np.isclose(film.relative_film_thickness(r["rpm"], r["temp_c"], r["load_kg"], r["oil"]), 1.0)


def test_direction_of_each_factor():
    h = lambda rpm=1000, t=60, load=60, oil="Keratech 22": film.relative_film_thickness(rpm, t, load, oil)
    assert h(rpm=2000) > h()  # faster: thicker film
    assert h(t=80) < h()  # hotter: thinner film
    assert h(load=150) < h()  # heavier: slightly thinner film
    assert np.isclose(h(load=150) / h(), (150 / 60) ** film.EXP_LOAD)
    assert h(oil="Foodlube High Torq 150") > 3 * h()  # VG 150 vs VG 22


def test_viscosity_at_40c_matches_datasheet():
    for name, oil in film.OILS.items():
        rho_40 = oil["rho_15"] * (1 - film.THERMAL_EXPANSION_PER_K * 25)
        assert np.isclose(film.dynamic_viscosity(40.0, name) / rho_40 * 1e6, oil["nu_40"])
        assert np.isclose(film.pressure_viscosity(50.0, name), oil["alpha_50"])
        assert np.isclose(film.pressure_viscosity(80.0, name), oil["alpha_80"])


def test_labels_exclusions_as_kappa():
    caps = with_run(telemetry_rows())
    labels, groups = herning_film(caps)
    kappa_labels, _ = herning(caps)
    assert [l is None for l in labels] == [k is None for k in kappa_labels]  # same excluded sweeps (D55)
    assert np.isclose(labels[0], film.relative_film_thickness(1500.0, 60.0, 60.0, "Keratech 22"))
    assert groups == [None] * len(caps)


def test_lubricant_campaign_keeps_100_rpm_and_low_temperatures():
    caps = with_run(telemetry_rows()).assign(run_dataset="herning_lubricant")
    labels, _ = herning_film(caps)
    # analysed, rpm target 100 (turns on the new rig), VFD off, cool-down, 37 C (kept), above 3600 rpm
    assert [l is not None for l in labels] == [True, True, False, False, True, False]


def test_log_label_is_the_log_of_the_label():
    caps = with_run(telemetry_rows())
    labels, _ = herning_film(caps)
    logs, _ = herning_film_log(caps)
    assert [l is None for l in logs] == [l is None for l in labels]
    assert np.isclose(logs[0], np.log(labels[0]))


def test_unknown_lubricant_stops():
    with pytest.raises(KeyError):
        herning_film(with_run(telemetry_rows(), lubricant="Some other oil"))
