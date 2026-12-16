#Requires -Version 7.0
# Run from the repository root with the project's Windows virtual environment.
$ErrorActionPreference = "Stop"
$python = (Resolve-Path ".venv\Scripts\python.exe").Path
$folder = ".cache/retries-" + [guid]::NewGuid().ToString("N")
New-Item -ItemType Directory -Path $folder | Out-Null
foreach ($stage in @("full", "selective")) {
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $launcher = Start-Process -FilePath $python -WindowStyle Hidden -PassThru `
        -ArgumentList @("invoices.py", "--collect", $stage, "--directory", $folder) `
        -RedirectStandardOutput "$folder/$stage.log" -RedirectStandardError "$folder/$stage.err"
    $peak = 0L
    while (-not $launcher.HasExited) {
        # A Windows venv can start a second Python process that owns the model.
        $workers = Get-Process -Name "python*" -ErrorAction SilentlyContinue |
            Where-Object { $_.Id -eq $launcher.Id -or $_.Parent.Id -eq $launcher.Id }
        foreach ($worker in $workers) {
            $peak = [Math]::Max($peak, [long]$worker.PeakWorkingSet64)
        }
        Start-Sleep -Milliseconds 250
    }
    $watch.Stop()
    if ($launcher.ExitCode -ne 0) { throw "Collection failed. See $folder/$stage.err" }
    Get-Content "$folder/$stage.log"
    [pscustomobject]@{
        Stage = $stage
        Seconds = [Math]::Round($watch.Elapsed.TotalSeconds, 2)
        PeakWorkerMiB = [Math]::Round($peak / 1MB, 1)
        Directory = $folder
    } | Format-List
}
