# Converts every source file of the November Herning lubricant campaign to the canonical dataset
# herning_lubricant (D311). Run from the repository root:
#     powershell -ExecutionPolicy Bypass -File scripts\convert_herning_lubricant.ps1
# Runs already converted (a folder with runs.parquet) are skipped on a restart; a run interrupted mid-conversion
# leaves a folder without runs.parquet: delete that folder by hand before restarting (D5). Status 'provisional' (D7):
# change it here before converting if the campaign is final. Everything printed goes to
# runs\convert_herning_lubricant.log as well. Set Windows not to sleep first.

$source = "$env:USERPROFILE\Documents\Data\AU Herning test rig"  # raw data outside the repo (2026-11-24)
$status = "provisional"
$log = "runs\convert_herning_lubricant.log"

# Every scope file of the campaign (the folders from 2026-11-09 on; the September run is dataset 'herning').
$files = Get-ChildItem -Path $source -Recurse -Filter "scope_*.h5" | Where-Object { $_.Name -ge "scope_20261109" } | Sort-Object Name
foreach ($f in $files) {
    $runId = "herning_lubricant_" + $f.BaseName.Replace("scope_", "")
    if (Test-Path "data\canonical\herning_lubricant\$runId\runs.parquet") {
        Write-Output "skip $runId (converted)" | Tee-Object -FilePath $log -Append
        continue
    }
    uv run python scripts/convert_herning.py $f.FullName data/canonical herning_lubricant $status 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { Write-Output "FAILED $runId" | Tee-Object -FilePath $log -Append; exit 1 }
}


# Features are a separate step (scripts/derive_features.py), run after the conversion (D316):
#     uv run python scripts/derive_features.py data/canonical herning_lubricant mssp_decimated data/derived/herning_lubricant/mssp_decimated.h5
