"""Class labels and groups, derived per dataset from the captures table (D147).

Label derivation lives here, not in the adapters (D4). Each function takes the captures
table and returns two lists, one entry per capture:
  label: the class, or None for captures without a class (e.g. unlabelled pretraining data)
  group: the unit that must stay on one side of the split, or None (D121)
"""

import json

import numpy as np

from harness import film, kappa


def cwru(captures):
    """CWRU (D118, D125): class = fault location, outer race with its clock hour ('outer@6');
    group = the faulty bearing's ID. Normal files (no fault) have neither: their healthy
    bearings are background, not test bearings (D125)."""
    labels, groups = [], []
    for c in captures.itertuples():
        if c.fault_location == "none":
            labels.append(None)
            groups.append(None)
            continue
        labels.append(f"outer@{int(c.clock_hour)}" if c.fault_location == "outer" else c.fault_location)
        groups.append(c.de_bearing if c.fault_end == "DE" else c.fe_bearing)
    return labels, groups


def cwru_zhao(captures):
    """CWRU, literature protocol of Zhao et al. (D167): ten classes, 'healthy' (normal file) and fault
    location with size ('inner_7', 'ball_14', 'outer_21', ...); outer race at 6 o'clock only, as their
    file list. group = the bearing's ID (the healthy file: none), kept in the window table; the split is
    by random windows (D167, D174), so groups do not constrain it."""
    labels, groups = [], []
    for c in captures.itertuples():
        if c.fault_location == "none":
            labels.append("healthy")
            groups.append(None)
            continue
        if c.fault_location == "outer" and c.clock_hour != 6:
            raise ValueError(f"run {c.run_id}: outer race at {c.clock_hour} o'clock; the protocol has 6 o'clock only")
        labels.append(f"{c.fault_location}_{int(c.fault_size_mil)}")
        groups.append(c.de_bearing if c.fault_end == "DE" else c.fe_bearing)
    return labels, groups


# Herning operating point and kappa as the MSSP code (D55), the same values as eda/herning/configs/band_check_herning.yaml.
# Viscosities: the MSSP fallback (the file's lubricant metadata has none); d_pw: the bearing's pitch diameter.
HERNING = {"rpm_per_cmd_hz": 59.5, "rpm_min": 50, "rpm_max": 3600, "temp_min_c": 38,
           "not_rotating_rpm_target": 100, "cooldown_temp_target": 25,
           "d_pw_mm": 38.0, "nu_40_cst": 22.0, "nu_100_cst": 4.1}

# Exclusion rules per Herning dataset (the rig changed between them). 'herning': the September run, as D55.
# 'herning_lubricant' (D312): the bearing turns at the 100 rpm target and the lowest step is 30 C, so neither is
# excluded; the cool-down (temperature target 25, only at the end of each run) and VFD off stay excluded.
EXCLUSIONS = {
    "herning": {"not_rotating_rpm_target": 100, "temp_min_c": 38},
    "herning_lubricant": {"not_rotating_rpm_target": None, "temp_min_c": None},
}


# Shaft speed per Herning dataset. 'command': frequency-converter command x 59.5 (D55: the measured rpm was unreliable
# on the September rig). 'measured': telem_rpm_meas (D366, as D360 for Paper 1: reliable on the November rig).
SPEED = {"herning": "command", "herning_lubricant": "measured"}


def herning_rpm(c, dataset):
    """Shaft speed in rpm of one capture, or of a table of captures, of a Herning dataset (SPEED)."""
    if SPEED[dataset] == "measured":  # stops on a dataset without a rule
        return c.telem_rpm_meas
    return c.telem_vfd_cmd_hz * HERNING["rpm_per_cmd_hz"]


def herning_operating_point(c):
    """(rpm, temperature in C) of one capture, or None if the sweep is excluded (D55, D312, D366).

    rpm = the dataset's speed (SPEED: VFD command x 59.5 for the September run, measured for the
    lubricant campaign); temperature = the Omron process value (measured on the housing). Excluded in
    every Herning dataset: cool-down tail (temperature target 25) and rpm outside 50-3600 (this
    includes VFD off). Excluded where EXCLUSIONS says so: bearing not rotating (rpm target 100) and
    temperature below a minimum. Needs the telemetry columns and run_dataset, which windows.select
    joins onto the captures.
    """
    h, rules = HERNING, EXCLUSIONS[c.run_dataset]  # stops on a dataset without rules
    rpm = herning_rpm(c, c.run_dataset)
    temp = c.telem_omron_pv_c
    excluded = (c.telem_temp_target == h["cooldown_temp_target"] or not h["rpm_min"] <= rpm <= h["rpm_max"]
                or c.telem_rpm_target == rules["not_rotating_rpm_target"]
                or (rules["temp_min_c"] is not None and temp < rules["temp_min_c"]))
    return None if excluded else (rpm, temp)


def herning(captures):
    """Herning (D55): label = kappa of the sweep's operating point (a number; regression, D58);
    group = None (random split, D169). Excluded sweeps get no label (herning_operating_point)."""
    h = HERNING
    labels = []
    for c in captures.itertuples():
        op = herning_operating_point(c)
        labels.append(None if op is None else kappa.kappa(op[0], op[1], h["d_pw_mm"], h["nu_40_cst"], h["nu_100_cst"]))
    return labels, [None] * len(labels)


def herning_film(captures):
    """Herning (D309): label = relative Hamrock-Dowson minimum film thickness of the sweep's operating
    point (harness/film.py; regression); group = None (random split, as D169).

    Operating point and exclusions as the kappa label (D55; per dataset, D312, D366). Oil = the run's lubricant (runs table);
    load = the run's nominal clamp load, test_parameters.expected_load_g in the file metadata (the
    load cell is not in the sweep telemetry; loads above 74 kg are estimates, +/-30 %). Needs the run
    columns, which windows.select joins onto the captures.
    """
    labels = []
    for c in captures.itertuples():
        op = herning_operating_point(c)
        load_kg = json.loads(c.run_extras)["test_parameters"]["expected_load_g"] / 1000.0
        labels.append(None if op is None else film.relative_film_thickness(op[0], op[1], load_kg, c.run_lubricant))
    return labels, [None] * len(labels)


def herning_film_log(captures):
    """Herning (D320): the natural logarithm of herning_film's label (the film-thickness formula is a product of
    powers, so its log is linear in the logs of the operating conditions); same exclusions and groups."""
    labels, groups = herning_film(captures)
    return [None if l is None else float(np.log(l)) for l in labels], groups


def synthetic(captures):
    """Synthetic data (D196): class = lubrication state (0, 1, 2); group = bearing."""
    return [int(c.state) for c in captures.itertuples()], [c.bearing for c in captures.itertuples()]


def synthetic_kappa(captures):
    """Synthetic data (D196): label = kappa_like of the operating point (regression); group = bearing."""
    return [float(c.kappa_like) for c in captures.itertuples()], [c.bearing for c in captures.itertuples()]


def synthetic_shared(captures):
    """Synthetic data, splits that share bearings between pretraining and test by design (D198:
    held-out operating points, departure runs): class = state; no group, so the bearing check (D121)
    does not apply. Captures are still kept apart (D33)."""
    return [int(c.state) for c in captures.itertuples()], [None] * len(captures)


def paderborn_lessmeier(captures):
    """Paderborn, Lessmeier et al. (2016) Section 7.3 (D220): class = 'healthy', 'OR' or 'IR'
    (lessmeier_class, D212) for the 15 bearings of their Table 10; every other bearing has no
    class (not used, D225). group = the bearing (split by bearing; D121, D129)."""
    from harness.protocols import LESSMEIER_7_3_BEARINGS  # here, so that labels.py does not load the adapter
    labels = [c.lessmeier_class if c.bearing in LESSMEIER_7_3_BEARINGS else None for c in captures.itertuples()]
    return labels, list(captures.bearing)


def hust(captures):
    """HUST (D226): seven classes, the fault code (N, I, O, B, IO, IB, OB), as Thuan & Hong's classification
    experiment; group = the test bearing (fault + bearing type, e.g. 'IO6206'), kept in the window table;
    the split is by random windows, so groups do not constrain it."""
    return list(captures.fault), list(captures.bearing)


def xjtu_sy_rul(captures):
    """XJTU-SY remaining useful life (D228): label = (N - n) / N for file (minute) n of a bearing with
    N files, i.e. RUL divided by the lifetime, linear from the start (DSCN, Wang et al., 2019; the
    inspection time of file n taken as n minutes, inferred). N is the bearing's file count from the
    dataset table (intro Table 2, checked at conversion, D224), not the number of selected captures.
    group = the bearing (split by bearing; D121, D231)."""
    from harness.data.xjtu_sy import BEARINGS  # here, so that labels.py does not load the adapter at import
    labels = [(BEARINGS[c.bearing][1] - c.file_number) / BEARINGS[c.bearing][1] for c in captures.itertuples()]
    return labels, list(captures.bearing)


def xjtu_sy_health_stage(captures):
    """XJTU-SY health stage (D191 task 3, D232 item 7): 'healthy' for minutes before the FPT,
    'degrading' from the FPT on (FPT from D230, harness/fpt.py). Bearings left out by D230 item 5
    have no label (they are used for pretraining only). group = the bearing."""
    from harness.fpt import XJTU_SY
    labels = [None if c.bearing not in XJTU_SY else ("healthy" if c.file_number < XJTU_SY[c.bearing] else "degrading")
              for c in captures.itertuples()]
    return labels, list(captures.bearing)


def uci_har(captures):
    """UCI HAR (D273): class = the activity (6 classes, activity_labels.txt); group = the subject. The
    official split is by subject (21 / 9 volunteers), so subjects stay on one side of it."""
    return list(captures.activity), list(captures.subject)


def speech_commands_v2(captures):
    """Speech Commands v0.02 (D274): class = the word (35 classes, the folder name); group = the speaker
    (the official lists assign whole speakers). The background-noise recordings have neither."""
    labels = [None if c.word == "_background_noise_" else c.word for c in captures.itertuples()]
    groups = [None if c.word == "_background_noise_" else c.speaker for c in captures.itertuples()]
    return labels, groups


def cinc2017(captures):
    """PhysioNet/CinC 2017 (D298): class = the recording's label in REFERENCE-v3.csv (N, A, O, ~); group = the
    recording, so its windows stay on one side of the split and of the probe's folds."""
    return list(captures.label), list(captures.record)


def official_label(captures):
    """The class label as distributed, for archives whose label column is the task (UCR/UEA, D275); no group
    (the archives give no unit such as subject or recording)."""
    return list(captures.label), [None] * len(captures)


LABELS = {"cwru": cwru, "cwru_zhao": cwru_zhao, "paderborn_lessmeier": paderborn_lessmeier, "herning": herning, "herning_film": herning_film, "herning_film_log": herning_film_log, "hust": hust, "synthetic": synthetic,
          "synthetic_kappa": synthetic_kappa, "synthetic_shared": synthetic_shared,
          "xjtu_sy_rul": xjtu_sy_rul, "xjtu_sy_health_stage": xjtu_sy_health_stage, "uci_har": uci_har,
          "speech_commands_v2": speech_commands_v2, "official_label": official_label, "cinc2017": cinc2017}
