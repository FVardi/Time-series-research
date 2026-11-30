# Ideas: quick tests of new models

Status: sandbox for quick tests; nothing here is a benchmark result (D306).

Exception to "a study asks one question": this folder holds many small tests; an idea that grows gets its
own study. Scores are on held-out training data (20 %); the test set is never scored.

    uv run python studies/ideas/quick.py studies/ideas/configs/example_forda.yaml

**New idea:** copy `models/example.py` to `models/<idea>.py` (it needs `pretrain` and `encode`), copy
`configs/example_forda.yaml` and change its `name`, `method` and settings section. For another dataset,
change the dataset part under `defaults:`.

**Compare with an existing method:** put `../../../configs/methods/<method>.yaml` under `defaults:` before
`common.yaml`, list the method under `compare:` and override its training length, so that it is trained as
long as the idea (D263). Its standard run has test scores, which are not comparable.

**Not supported yet** (`quick.py` stops): regression, Paderborn (protocol with combinations), XJTU-SY options.

**Promote** an idea that works: move it to `harness/methods/` (it then also needs `save`), add it to
`METHODS` in `scripts/pretrain.py`, and add configs, a card and a test. Only then is it run on the test set.

## Log

| idea | question | outcome |
|---|---|---|
| example | none: shows the interface | – |
| ts2vec_tfc (M11 a) | does TF-C's time-frequency consistency, at the top level only, improve TS2Vec's representation? | FordA, seeds 0-4, one fixed holdout (721 series), mean accuracy at 1 / 10 / 100 % labels: 0.867 / 0.910 / 0.930 vs TS2Vec 0.843 / 0.900 / 0.928 and \|FFT\| 0.835 / 0.925 / 0.936. Paired to TS2Vec: +0.024 (5 of 5 seeds, p = 0.03 uncorrected) / +0.010 (3 of 5) / +0.003 (3 of 5); below \|FFT\| in 4 of 5 seeds at 10 and 100 %. Repeating seed 0 changes accuracy by up to 0.014 (GPU not deterministic). Runs: `runs/ideas/20261130_100900_ts2vec_tfc_forda`; first single-seed run `20261130_095602_ts2vec_tfc_forda` |
| ts2vec_tfc (M11 a), HUST | does the gain over TS2Vec at 1 % labels carry over to HUST? | HUST, seeds 0-4, one fixed holdout (2,800 windows, 54 % overlap a fit window as in D226's protocol), mean accuracy at 1 / 10 / 100 % labels: 0.752 / 0.901 / 0.953 vs TS2Vec 0.653 / 0.847 / 0.928 and \|FFT\| 0.788 / 0.954 / 0.993. Better than TS2Vec in 5 of 5 seeds at every budget (+0.099 / +0.054 / +0.025; p = 0.02 / 0.004 / 0.001 uncorrected), below \|FFT\| in 5 of 5 at every budget (-0.036 / -0.053 / -0.040). Run: `runs/ideas/20261130_104931_ts2vec_tfc_hust` |
