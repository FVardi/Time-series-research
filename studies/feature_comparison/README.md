# Feature comparison: how do calculated features behave?

Status: started; two feature sets (statistics of the raw signal and of its squared envelope).

Looks at features calculated from windows: how they evolve with the labels and operating conditions, how they
relate to each other, and how they behave over time. For looking only: no probe and no benchmark result.
Training windows only, as recorded (not standardised).

    uv run python studies/feature_comparison/compute.py studies/feature_comparison/configs/forda.yaml

then open `feature_plots.ipynb` and set `RUN` to the folder it printed (clear outputs before committing, D100).

**New feature set:** add `features/<name>.py` with `compute(x, fs)` (one window, 1-D) returning
`{feature name: value}`, and list it under `feature_sets` in the config.

**New dataset:** a config with `defaults: [../../../configs/datasets/<dataset>.yaml]`, `name`, `feature_sets` and
`variables` (columns of the captures or telemetry table, or `label`). Paderborn also needs `combination`.
Herning's dataset part reads stored features instead of signals, so it needs its own `windows` section.

**Keep a feature set** that turns out useful: move it to `harness/features/` or `harness/baselines/`.
