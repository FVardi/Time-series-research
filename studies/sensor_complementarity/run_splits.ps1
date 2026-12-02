# Runs the sensor-complementarity study's configs (D317, D318, D320), CPU only, from the repository root:
#     powershell -ExecutionPolicy Bypass -File studies\sensor_complementarity\run_splits.ps1
# Split seed 0 is the standard config (configs/mssp_herning_lubricant_<v>.yaml), seeds 1-4 its _split<s> variants;
# each also with the log target (_log, _log_split<s>; D320).
# Each config: scripts/pretrain.py, then scripts/evaluate.py; stops at the first failure. A config is skipped when it
# has a finished run (summary.csv) newer than the stored features, so a rebuilt features file reruns everything.
# Do not run while a conversion writes into data/canonical/herning_lubricant: the half-written run has no
# runs.parquet yet and loading the dataset fails. Finishes with collect.py and per_oil.py.
$log = "runs\sensor_complementarity_splits.log"
$features = (Get-Item "data\derived\herning_lubricant\mssp_decimated.h5").LastWriteTime
foreach ($t in "", "_log") {  # target: h_rel, ln(h_rel)
  foreach ($s in 0, 1, 2, 3, 4) {
    foreach ($v in "both", "ae", "ul") {
        $name = if ($s -eq 0) { "mssp_herning_lubricant_$v$t" } else { "mssp_herning_lubricant_$v${t}_split$s" }
        $done = Get-ChildItem runs -Directory -Filter "*_$name" |
            Where-Object { (Test-Path "$($_.FullName)\summary.csv") -and $_.CreationTime -gt $features }
        if ($done) { Write-Output "skip $name (finished after the features)" | Tee-Object -FilePath $log -Append; continue }
        uv run --no-sync python scripts/pretrain.py "configs/$name.yaml" 2>&1 | Tee-Object -FilePath $log -Append
        if ($LASTEXITCODE -ne 0) { Write-Output "FAILED $name (pretrain); stopping" | Tee-Object -FilePath $log -Append; exit 1 }
        $folder = (Get-ChildItem runs -Directory -Filter "*_$name" | Sort-Object Name | Select-Object -Last 1).FullName
        uv run --no-sync python scripts/evaluate.py $folder 2>&1 | Tee-Object -FilePath $log -Append
    }
  }
}
uv run --no-sync python studies/sensor_complementarity/collect.py 2>&1 | Tee-Object -FilePath $log -Append
uv run --no-sync python studies/sensor_complementarity/per_oil.py 2>&1 | Tee-Object -FilePath $log -Append
