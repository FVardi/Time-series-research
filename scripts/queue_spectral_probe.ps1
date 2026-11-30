# Spectral probe (D303, D304) on the data-driven bands (D302): ridge probes on the stored representations of the
# SSL runs and baselines (and the FFT reference) predict the relative band energies of the test windows.
# From the repository root:
#     powershell -ExecutionPolicy Bypass -File scripts\queue_spectral_probe.ps1                  # every config without up-to-date results
#     powershell -ExecutionPolicy Bypass -File scripts\queue_spectral_probe.ps1 -Names cwru,hust  # these configs (results replaced)
# Configs: studies/spectral_probe/configs/<name>.yaml (made by hand, or by studies/spectral_probe/make_configs.py);
# each writes studies/spectral_probe/results/<name>.csv when all its runs are probed. Without -Names, a config runs if
# its results are missing or older than the config (so a changed or regenerated config reruns; make_configs.py
# rewrites a config only when it changes). Restartable. Can run next to the training queues (CPU only).
# Everything printed goes to runs\queue_spectral_probe.log as well. Set Windows not to sleep first.

param([string[]]$Names)

$last = @("paderborn", "tfc_sleepeeg")  # the slowest (140 runs; about 371,000 training windows), so they run at the end
if (-not $Names) {
    $Names = Get-ChildItem studies\spectral_probe\configs -Filter *.yaml | Where-Object {
                 $results = "studies\spectral_probe\results\$($_.BaseName).csv"
                 -not (Test-Path $results) -or (Get-Item $results).LastWriteTime -lt $_.LastWriteTime
             } | ForEach-Object { $_.BaseName } | Where-Object { $_ -ne "xjtu_sy" } | Sort-Object  # XJTU-SY: no runs listed
    $Names = @($Names | Where-Object { $_ -notin $last }) + @($Names | Where-Object { $_ -in $last })
}

$log = "runs\queue_spectral_probe.log"
foreach ($name in $Names) {
    "=== $name  $(Get-Date -Format s)" | Tee-Object -FilePath $log -Append
    # --no-sync: use the environment as it is installed; uv does not try to install changed dependencies first
    uv run --no-sync python studies/spectral_probe/probe_spectral.py "studies/spectral_probe/configs/$name.yaml" 2>&1 |
        Tee-Object -FilePath $log -Append | Out-Host
    if ($LASTEXITCODE -ne 0) { "FAILED $name" | Tee-Object -FilePath $log -Append }
}
"=== spectral probe queue done  $(Get-Date -Format s)" | Tee-Object -FilePath $log -Append
