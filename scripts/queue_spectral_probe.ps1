# Spectral probe (D303) on the data-driven bands (D302): ridge probes on the stored representations of the SSL
# runs and baselines (and the FFT reference) predict the spectral targets of the test windows. For every study
# config with runs: FordA, CWRU, HUST, Paderborn (XJTU-SY has no runs in its config). From the repository root:
#     powershell -ExecutionPolicy Bypass -File scripts\queue_spectral_probe.ps1
# Each config replaces studies/spectral_probe/results/<name>.csv. Paderborn (140 runs) takes the longest, so it
# runs last. Can run next to the training queues (CPU only).
# Everything printed goes to runs\queue_spectral_probe.log as well. Set Windows not to sleep first.

$log = "runs\queue_spectral_probe.log"
foreach ($name in @("forda", "cwru", "hust", "paderborn")) {
    "=== $name  $(Get-Date -Format s)" | Tee-Object -FilePath $log -Append
    # --no-sync: use the environment as it is installed; uv does not try to install changed dependencies first
    uv run --no-sync python studies/spectral_probe/probe_spectral.py "studies/spectral_probe/configs/$name.yaml" 2>&1 |
        Tee-Object -FilePath $log -Append | Out-Host
    if ($LASTEXITCODE -ne 0) { "FAILED $name" | Tee-Object -FilePath $log -Append }
}
"=== spectral probe queue done  $(Get-Date -Format s)" | Tee-Object -FilePath $log -Append
