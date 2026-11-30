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
