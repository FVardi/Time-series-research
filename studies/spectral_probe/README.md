# Spectral probe (D244)

Status: active. Probes run on FordA, CWRU, HUST and Paderborn with all finished runs (2026-11-17; catch24 dropped, D268), premise tests (a) and (c) on the same four (results kept; no longer shown in the notebook, and premise test (b) removed, D271). η² (D270) on the same four (2026-11-18). Probe and η² rerun on the data-driven bands (D302, D303) on the same four (2026-11-27; Paderborn still on its 64 kHz runs, D300); premise tests not rerun. Open: CWRU's other methods and XJTU-SY (waiting for runs).

Do the SSL representations hold the spectrum of their input, in a form a linear probe can read?
Nothing is retrained: the stored representations (`seed_0/Z_*.npy`) of existing runs are probed for
spectral targets computed from the windows each encoder received (rebuilt with the run's own config
and checked against its `windows.csv`).

Target per window and channel (D304): the relative energy of every data-driven band (D302), log share of
the window's total energy (D303). Before D304 also log band energy, log total energy and the spectral
centroid (16 equal-width bands, D244). One ridge probe per target, trained at the dataset's benchmark label budgets (D307; unstratified subsets, D170;
before D307 all training windows only, D246), alpha from 10⁻⁶…10⁸ (D246), scored by test R²; floor and FFT reference rows.

One config per dataset in `configs/`, listing the runs: FordA, CWRU, HUST, Paderborn and XJTU-SY by hand; the
other benchmark datasets made by `make_configs.py` (D304; rerun it as more runs finish). All configs without
results: `powershell -ExecutionPolicy Bypass -File scripts\queue_spectral_probe.ps1`. Single configs:

    uv run --no-sync python studies/spectral_probe/probe_spectral.py studies/spectral_probe/configs/forda.yaml
    uv run --no-sync python studies/spectral_probe/probe_spectral.py studies/spectral_probe/configs/cwru.yaml
    uv run --no-sync python studies/spectral_probe/probe_spectral.py studies/spectral_probe/configs/hust.yaml
    uv run --no-sync python studies/spectral_probe/probe_spectral.py studies/spectral_probe/configs/paderborn.yaml
    uv run --no-sync python studies/spectral_probe/probe_spectral.py studies/spectral_probe/configs/xjtu_sy.yaml

Premise tests (a) (D245) and (c) (D252): the spectral targets themselves as features for the benchmark's
logreg probe, all together (a) and each band's relative energy on its own (c), with the same configs:

    uv run --no-sync python studies/spectral_probe/classify_spectral.py studies/spectral_probe/configs/forda.yaml

(and `cwru`, `hust`, `paderborn`, `xjtu_sy`), written to `results/<config name>_classify.csv` (a) and `results/<config name>_bands.csv` (c).
Class contrast of the bands (D270): η² of each relative band energy over the training windows (signal
and labels only), against the bands' probe R² in the notebook:

    uv run --no-sync python studies/spectral_probe/band_eta2.py studies/spectral_probe/configs/cwru.yaml

(and `forda`, `hust`, `paderborn`; regression runs skipped), written to `results/<config name>_eta2.csv`.
Figures (run from the repo root; clear the outputs before committing):
- `spectral_probe.ipynb`: how well the bands are read from the SSL representations and the FFT reference (R²),
  and against each band's η² (D270).
- `band_spectra.ipynb`: the spectra of any dataset config's windows per class (built from `configs/datasets/`,
  no runs needed), with the data-driven bands (D302) and η² per FFT bin under the class spectra (D271, D290).

Data-driven bands (D302; rule and settings in `data_bands.py`, no labels used), for every dataset config:

    uv run --no-sync python studies/spectral_probe/find_bands.py              # or: ... find_bands.py cwru hust

written to `results/data_bands.csv` (one row per dataset, channel and band) and `results/data_bands/<dataset>.png`.
The probe and η² use these bands since D303 (`bands: data_driven` in the study configs, computed from each
run's own training windows); `n_bands: 16` gives D244's equal-width bands.

`probe_spectral.py` writes `results/<config name>.csv`: one row per run (or `fft_reference`), label fraction, probe
(`ridge`, `floor_mean`), channel and target, with the band edges (cycles per sample, and Hz where
the sample rate is known), the chosen alpha and the test R². With `per_bearing: true` (XJTU-SY, D265) also `results/<config name>_per_bearing.csv`:
Pearson's r between predictions and targets within each test bearing.
