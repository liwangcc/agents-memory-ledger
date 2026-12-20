param([int]$Trainer = 0)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '4'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$python = (Get-Command python.exe).Source
function Invoke-LocalBenchmark {
    param([string]$Tag,[string[]]$Parameters,[switch]$Measure)
    $out = Join-Path $PSScriptRoot $Tag
    Write-Output "$(Get-Date -Format o) start $Tag"
    $process = Start-Process -FilePath $python -WorkingDirectory $PSScriptRoot -ArgumentList (@('-B','-u') + $Parameters) -WindowStyle Hidden -RedirectStandardOutput "$out.log" -RedirectStandardError "$out.err.log" -PassThru
    if ($Measure) {
        try { & "$PSScriptRoot\monitor.ps1" -Runner $process.Id -Tag $Tag -OutputFolder $PSScriptRoot }
        catch { Write-Warning "GPU sampler error for $Tag $_" }
    }
    $process.WaitForExit()
    if ($process.ExitCode -ne 0) {
        Get-Content -LiteralPath "$out.err.log" -Tail 16
        throw "$Tag failed with $($process.ExitCode)"
    }
    Write-Output "$(Get-Date -Format o) complete $Tag"
}
if ($Trainer -gt 0) {
    $running = Get-Process -Id $Trainer -ErrorAction SilentlyContinue
    if ($running -and $running.ProcessName -eq 'wsl') {
        Write-Output "$(Get-Date -Format o) waiting for 0.8B training and validation"
        $running.WaitForExit()
    }
}
if ((Get-Content run-08.log -Tail 1) -ne 'complete 08') { throw 'Check 0.8B log before starting native benchmarks' }
$failures = @()
if (-not (Test-Path '2b/e2.safetensors')) {
    try { Invoke-LocalBenchmark -Tag 'fetch-e2' -Parameters @('collect.py','primary') }
    catch { $failures += 'fetch-e2'; Write-Warning "$_" }
}
if (Test-Path '2b/e2.safetensors') {
    if (-not (Test-Path 'windows-ext-8.json')) {
        try { Invoke-LocalBenchmark -Tag 'windows-8' -Parameters @('windows_eval.py','8') }
        catch { $failures += 'windows-8'; Write-Warning "$_" }
    }
    if (-not (Test-Path 'deploy-2b/two-hop.json')) {
        try { Invoke-LocalBenchmark -Tag 'deploy-2b' -Parameters @('service.py','2b','deploy-2b') -Measure }
        catch { $failures += 'deploy-2b'; Write-Warning "$_" }
    }
    if (-not (Test-Path 'windows-16.json')) {
        try { Invoke-LocalBenchmark -Tag 'windows-16' -Parameters @('windows_eval.py','16') }
        catch { $failures += 'windows-16'; Write-Warning "$_" }
    }
}
if (-not (Test-Path 'deploy-08/two-hop.json')) {
    try { Invoke-LocalBenchmark -Tag 'deploy-08' -Parameters @('service.py','08','deploy-08') -Measure }
    catch { $failures += 'deploy-08'; Write-Warning "$_" }
}
if ($failures.Count -gt 0) { throw "Review failed stages $failures" }
Write-Output "$(Get-Date -Format o) native benchmarks completed"
