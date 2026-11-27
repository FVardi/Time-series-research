# Spectral probe (D303, D304) on the data-driven bands (D302): ridge probes on the stored representations of the
# SSL runs and baselines (and the FFT reference) predict the relative band energies of the test windows.
# From the repository root:
#     powershell -ExecutionPolicy Bypass -File scripts\queue_spectral_probe.ps1                  # every config without results yet
#     powershell -ExecutionPolicy Bypass -File scripts\queue_spectral_probe.ps1 -Names cwru,hust  # these configs (results replaced)
# Configs: studies/spectral_probe/configs/<name>.yaml (made by hand, or by studies/spectral_probe/make_configs.py);
# each writes studies/spectral_probe/results/<name>.csv when all its runs are probed. Restartable: without -Names,
# configs whose results exist are skipped. Can run next to the training queues (CPU only).
# Everything printed goes to runs\queue_spectral_probe.log as well. Set Windows not to sleep first.

param([string[]]$Names)

$last = @("tfc_sleepeeg")  # about 371,000 training windows: the slowest, so it runs at the end
if (-not $Names) {
    $Names = Get-ChildItem studies\spectral_probe\configs -Filter *.yaml | ForEach-Object { $_.BaseName } |
             Where-Object { -not (Test-Path "studies\spectral_probe\results\$_.csv") } | Sort-Object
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
