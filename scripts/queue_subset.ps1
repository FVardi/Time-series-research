# Runs the standard configs of the benchmark subset (D276), seed 0 (D239). Two queues, which can run at the same
# time in two terminals from the repository root:
#     powershell -ExecutionPolicy Bypass -File scripts\queue_subset.ps1 -Queue gpu
#     powershell -ExecutionPolicy Bypass -File scripts\queue_subset.ps1 -Queue cpu
# gpu: TS2Vec, TS-TCC, TF-C, TF-JEPA per dataset, smallest datasets first; SleepEEG and Speech Commands late;
#      TF-JEPA on Paderborn last (width 5,120, about 17 GB on the GPU, estimated; D276). No TF-JEPA on Speech Commands.
# cpu: the baselines |FFT| and MiniRocket.
# Finished configs are skipped (also those that ran before this queue), so the queue can be restarted.
# Paderborn configs go through scripts/run_combinations.py (all 10 combinations, D220), the others through
# scripts/pretrain.py followed by scripts/evaluate.py. FEI is added when its adapter exists.
# Everything printed goes to runs\queue_subset_<queue>.log as well. Set Windows not to sleep first.
# Needs the converted data (once):
#     uv run python scripts/convert_ucr_uea.py data/raw data/canonical
#     uv run python scripts/convert_uci_har.py "data/raw/uci_har/UCI HAR Dataset" data/canonical
#     uv run python scripts/convert_tfc_sets.py data/raw data/canonical
#     uv run python scripts/convert_speech_commands_v2.py data/raw/speech_commands_v2 data/canonical

param([ValidateSet("gpu", "cpu")][string]$Queue = "gpu")

$datasets = @("uea_basicmotions", "tfc_epilepsy", "ucr_acsf1", "uea_uwavegesturelibrary", "uea_epilepsy", "ucr_phoneme",
              "ucr_refrigerationdevices", "cwru", "ucr_fordb", "forda", "uci_har", "tfc_ecg", "hust", "paderborn",
              "tfc_sleepeeg", "speech_commands_v2")
$ssl = @("ts2vec", "tstcc", "tfc", "tfjepa")
$skip = @("tfjepa_speech_commands_v2", "tfjepa_paderborn",  # none / run last
           "minirocket_tfc_sleepeeg",
           "tstcc_speech_commands_v2")  # D282: the official model does not fit on the GPU at 16,000 samples  # D281: its probe would take days and hold about 30 GB of RAM; not run for now
$queues = @{
    gpu = @(foreach ($d in $datasets) { foreach ($m in $ssl) { if ("${m}_$d" -notin $skip) { "${m}_$d" } } }) + @("tfjepa_paderborn")
    cpu = @(foreach ($d in $datasets) { foreach ($m in @("fft", "minirocket")) { if ("${m}_$d" -notin $skip) { "${m}_$d" } } })
}

$log = "runs\queue_subset_$Queue.log"
foreach ($name in $queues[$Queue]) {
    $combinations = $name -like "*_paderborn"
    # finished = for Paderborn the combinations table exists; otherwise seed 0 stored and the run evaluated
    if ($combinations) {
        $done = Get-ChildItem runs -File -Filter "*_$($name)_combinations.csv" -ErrorAction SilentlyContinue
    } else {
        $done = Get-ChildItem runs -Directory -Filter "*_$name" -ErrorAction SilentlyContinue |
                Where-Object { (Test-Path (Join-Path $_.FullName "seed_0\Z_test.npy")) -and
                               (Test-Path (Join-Path $_.FullName "results.csv")) }
    }
    if ($done) { "skip $name (finished: $($done[0].Name))" | Tee-Object -FilePath $log -Append; continue }

    "=== $name  $(Get-Date -Format s)" | Tee-Object -FilePath $log -Append
    # --no-sync: use the environment as it is installed; uv does not try to install changed dependencies first
    if ($combinations) {
        uv run --no-sync python scripts/run_combinations.py "configs/$name.yaml" --seeds 0 2>&1 | Tee-Object -FilePath $log -Append | Out-Host
        if ($LASTEXITCODE -ne 0) { "FAILED $name" | Tee-Object -FilePath $log -Append }
        continue
    }
    uv run --no-sync python scripts/pretrain.py "configs/$name.yaml" --seeds 0 2>&1 | Tee-Object -FilePath $log -Append |
        Tee-Object -Variable out | Out-Host  # shown, logged and kept in $out
    $match = $out | Select-String "^Done: (.+)$"
    if (-not $match) { "FAILED pretraining $name" | Tee-Object -FilePath $log -Append; continue }
    $folder = $match[0].Matches[0].Groups[1].Value  # this config's run folder
    uv run --no-sync python scripts/evaluate.py $folder 2>&1 | Tee-Object -FilePath $log -Append | Out-Null
    if ($LASTEXITCODE -ne 0) { "FAILED evaluating $name ($folder)" | Tee-Object -FilePath $log -Append }
    else { "evaluated $folder" | Tee-Object -FilePath $log -Append }
}
"=== $Queue queue done  $(Get-Date -Format s)" | Tee-Object -FilePath $log -Append
