# Recomputes the whole sensor-complementarity study after new runs arrive (D330), from the repository root:
#     powershell -ExecutionPolicy Bypass -File studies\sensor_complementarity\run_all.ps1
# 1. converts new campaign files (already converted runs are skipped);
# 2. stops if a slip-ring-connected run is not in configs/datasets/herning_lubricant.yaml yet (add its run ID there,
#    then start again);
# 3. adds the new runs' statistics to the stored features (--update: existing rows are copied, not recomputed);
# 4. reruns the probes on the random splits (run_splits.ps1: configs older than the features; collect, per oil),
#    LightGBM, ridge on log RMS, the information split, the CCA and the held-out temperatures and loads.
# The correlation notebook (correlations.ipynb) is run by hand afterwards. CPU only. Stops at the first failure
# (by exit code: the warnings Python prints on stderr, e.g. about triton, are not failures).
$log = "runs\sensor_complementarity_all.log"
function Step($what, [scriptblock]$cmd) {
    Write-Output "=== $what" | Tee-Object -FilePath $log -Append
    & $cmd 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { Write-Output "FAILED: $what" | Tee-Object -FilePath $log -Append; exit 1 }
}
Step "convert new runs" { powershell -ExecutionPolicy Bypass -File scripts\convert_herning_lubricant.ps1 }
Step "check the study's run list" { uv run --no-sync python studies/sensor_complementarity/check_runs.py }
Step "update stored features" { uv run --no-sync python scripts/derive_features.py data/canonical herning_lubricant mssp_decimated data/derived/herning_lubricant/mssp_decimated.h5 --update }
Step "probes on random splits" { powershell -ExecutionPolicy Bypass -File studies\sensor_complementarity\run_splits.ps1 }
Step "LightGBM" { uv run --no-sync python studies/sensor_complementarity/lightgbm_probe.py }
Step "ridge on log RMS" { uv run --no-sync python studies/sensor_complementarity/log_rms_probe.py }
Step "information split" { uv run --no-sync python studies/sensor_complementarity/information_split.py }
Step "CCA" { uv run --no-sync python studies/sensor_complementarity/cca.py }
Step "held-out temperatures and loads" { uv run --no-sync python studies/sensor_complementarity/holdout.py }
Write-Output "Done. Open studies/sensor_complementarity/correlations.ipynb and run all cells." | Tee-Object -FilePath $log -Append
