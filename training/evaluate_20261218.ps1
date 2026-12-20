# Internal development and then frozen comparisons. Never starts training.
[CmdletBinding()]
param([Parameter(Mandatory)][ValidateSet('Develop','Compare')][string]$Stage)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
. .\training\run_20261218.ps1 -Action Verify
$py = '.\.venv\Scripts\python.exe'
$out = '.\results\recall-candidates-20261218'
$profiles = @('standard', 'instinct-2b-bf16', 'instinct-2b-int8')
function Invoke-OfflineScore([string[]]$Arguments) {
    & wsl.exe -d Ubuntu -u root --exec bash training/evaluate_20261218.sh @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Offline evaluation stopped at $Arguments" }
}
if ($Stage -eq 'Develop') {
    if (Test-Path -LiteralPath "$out\frozen.json") { throw 'Already frozen' }
} else {
    & $py -B -X utf8 training/score_20261218.py verify
    if ($LASTEXITCODE -ne 0) { throw 'Invalid selection' }
    & $py -B -X utf8 training/fixtures_20261218.py
    if ($LASTEXITCODE -ne 0) { throw 'Fixture failure' }
    $inputs = (wsl.exe -d Ubuntu -u root --exec wslpath -a "$env:TEMP\ledger-eval-20261218\fixtures.json").Trim()
    if ($LASTEXITCODE -ne 0 -or -not $inputs) { throw 'Missing WSL path' }
}
$initial = Get-RecallService
$restore = $initial.service.running -and $initial.semantic.enabled
if ($restore -and ($initial.semantic.device -ne 'cuda' -or $initial.semantic.state -ne 'ready' -or
    -not $initial.semantic.judge_loaded -or $initial.semantic.judge_profile -ne 'instinct-2b-int8')) {
    throw 'Unexpected service state. No service changed.'
}
try {
    if ($restore) {
        Invoke-RecallService stop
        $oldDevice = $env:SEMANTIC_DEVICE
        $oldVisible = $env:CUDA_VISIBLE_DEVICES
        try {
            $env:SEMANTIC_DEVICE = 'cpu'
            $env:CUDA_VISIBLE_DEVICES = '-1'
            Invoke-RecallService start
        } finally {
            $env:SEMANTIC_DEVICE = $oldDevice
            $env:CUDA_VISIBLE_DEVICES = $oldVisible
        }
        Wait-RecallDevice cpu
    }
    foreach ($p in $profiles) {
        foreach ($prefix in @('','old-')) {
            $name = "$prefix$p"
            if ($Stage -eq 'Develop') {
                if (Test-Path -LiteralPath "$out\development\$name.json") { continue }
                $params = @('dev',$p)
                if ($prefix) { $params += '--old' }
            } else {
                $params = @('evaluate',$name,$inputs)
            }
            Write-Output "START $Stage $name"
            Invoke-OfflineScore -Arguments $params
        }
    }
} finally {
    if ($restore) {
        Invoke-RecallService stop
        Invoke-RecallService start
        Wait-RecallDevice cuda
    }
}
if ($Stage -eq 'Develop') {
    & $py -B -X utf8 training/score_20261218.py freeze
    if ($LASTEXITCODE -ne 0) { throw 'Freeze failed' }
} else {
    Invoke-OfflineScore -Arguments @('evaluate','summary',$inputs)
}
Write-Output "$Stage COMPLETE"
