#Requires -Version 7.2
# Launch a temporary loopback-only model server. Run from the repository root.
param(
    [string]$Answers = "repeat-coder.jsonl",
    [ValidateRange(1024, 65535)][int]$Port = 18193,
    [switch]$Cpu
)
$ErrorActionPreference = "Stop"
$model = ".cache/coder3b.gguf"
if (Test-Path -LiteralPath $Answers) { throw "Choose a fresh -Answers path" }
$expected = "724fb256bec1ff062b2f65e4569e871ad2e95ab2a3989723d1769c54294730b7"
if ((Get-FileHash -LiteralPath $model).Hash -ne $expected) {
    throw "Unexpected Qwen model. Check the file and revision in TUTORIAL.md"
}
$binary = (Resolve-Path ".cache/llama-b13372/llama-server.exe").Path
$python = (Resolve-Path ".venv/Scripts/python.exe").Path
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    throw "Port is busy. Use a different -Port"
}
$device = if ($Cpu) { "none" } else { "Vulkan0" }
$layers = if ($Cpu) { "0" } else { "99" }
$log = ".cache/llama-" + [guid]::NewGuid().ToString("N")
$server = $null
$previousKey = $env:LLAMA_API_KEY
$previousRunKey = $env:CASCADEBRAKE_LOCAL_KEY
try {
    $env:LLAMA_API_KEY = [Convert]::ToHexString([Security.Cryptography.RandomNumberGenerator]::GetBytes(32))
    $env:CASCADEBRAKE_LOCAL_KEY = $env:LLAMA_API_KEY
    $server = Start-Process -FilePath $binary -ArgumentList @(
        "-m", $model, "--host", "127.0.0.1", "--port", $Port, "--no-ui", "--no-slots",
        "--cors-origins", "localhost", "--no-agent",
        "--device", $device, "-ngl", $layers, "-c", "512", "-np", "1", "-b", "256",
        "-ub", "128", "-t", "6", "--cache-ram", "0"
    ) -PassThru -WindowStyle Hidden -RedirectStandardOutput "$log.out" -RedirectStandardError "$log.err"
    $timer = [Diagnostics.Stopwatch]::StartNew()
    while ($true) {
        if ($server.HasExited -or $timer.Elapsed.TotalSeconds -gt 120) {
            throw "Server did not start. See $log.err"
        }
        try {
            $health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -NoProxy -TimeoutSec 3
            if ($health.status -eq "ok") { break }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    $owner = Get-NetTCPConnection -LocalPort $Port -LocalAddress "127.0.0.1" -State Listen
    if ($owner.OwningProcess -ne $server.Id) { throw "Unexpected listener" }
    & $python -u reviewer.py --local-port $Port --answers $Answers
    if ($LASTEXITCODE -ne 0) { throw "Review failed. See $log.err" }
    Write-Output ("Elapsed seconds including startup: " + $timer.Elapsed.TotalSeconds)
} finally {
    $env:LLAMA_API_KEY = $previousKey
    $env:CASCADEBRAKE_LOCAL_KEY = $previousRunKey
    if ($server -and -not $server.HasExited) { Stop-Process -InputObject $server -ErrorAction SilentlyContinue }
}
