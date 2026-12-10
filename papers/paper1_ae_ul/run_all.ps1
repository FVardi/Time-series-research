# Runs Paper 1's scripts in order (D356), from the repository root:
#     powershell -ExecutionPolicy Bypass -File papers\paper1_ae_ul\run_all.ps1
# To keep it running when the terminal is closed, start it in its own window instead:
#     Start-Process powershell -ArgumentList "-NoExit -ExecutionPolicy Bypass -File papers\paper1_ae_ul\run_all.ps1"
# Order: export the sweeps; tests and iso-film; random splits; tuned LightGBM (the long step); SHAP (needs the tuned
# parameters and results/clusters.csv from correlations.ipynb); hold-outs. Each step's output goes to the log too.
# Stops at the first failure (by exit code). correlations.ipynb and labels.ipynb are run by hand.
$log = "papers\paper1_ae_ul\results\run_all.log"
New-Item -ItemType Directory -Force -Path "papers\paper1_ae_ul\results" | Out-Null
function Step($what, $script) {
    Write-Output "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm') $what" | Tee-Object -FilePath $log -Append
    uv run --no-sync python "papers/paper1_ae_ul/$script" 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { Write-Output "FAILED: $what" | Tee-Object -FilePath $log -Append; exit 1 }
}
Step "export the sweeps" "export_sweeps.py"
Step "correlation tests" "correlation_tests.py"
Step "iso-film test" "iso_film.py"
Step "random splits (ridge, LightGBM defaults)" "random_splits.py"
Step "LightGBM tuned" "lightgbm_tuned.py"
Step "SHAP per cluster" "shap_clusters.py"
Step "hold-outs" "holdout.py"
Write-Output "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm') done" | Tee-Object -FilePath $log -Append
