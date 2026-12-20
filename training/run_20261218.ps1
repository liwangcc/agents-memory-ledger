# Entry point for the local Windows + WSL2 training host.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('Check', 'Run', 'Verify')][string]$Action,
    [switch]$UserConfirmed
)
$ErrorActionPreference = 'Stop'
if ($Action -eq 'Run' -and -not $UserConfirmed) { throw 'Stop. Explicit user confirmation is required.' }
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
if ((Get-Location).Path -ne 'C:\aiprojects\agents-memory-ledger') { throw 'Wrong workspace' }
$pinned = @{
    'training\recall_20261218.py' = '29220E1FE0E1F7F06457586F69E7F99576C768272EA0C2039189319352A669D2'
    'training\fit_20261218.py' = '69E3E83AEA1421729E29F04DCA4E7EBA5B8CC9E2A0E90AD5D432017F1AA08307'
    'training\run_20261218.sh' = 'C436D2D6FDCF4E567820325AF37434252079BC7C657821F560822B7530CF415E'
}
foreach ($file in $pinned.Keys) {
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $pinned[$file]) { throw "Changed file $file" }
}
$serviceCli = Join-Path $env:LOCALAPPDATA 'Programs\AgentsMemoryLedger\venv\Scripts\agents-memory-ledger.exe'
$dataDir = Join-Path $env:LOCALAPPDATA 'AgentsMemoryLedger\standalone'

function Invoke-RecallStage([string[]]$Options) {
    & wsl.exe -d Ubuntu -u root --exec bash training/run_20261218.sh @Options
    if ($LASTEXITCODE -ne 0) { throw "WSL failed ($LASTEXITCODE) at $Options" }
}

function Get-RecallService {
    $json = & $serviceCli status --data-dir $dataDir
    if ($LASTEXITCODE -ne 0) { throw 'Cannot inspect local service' }
    return ($json | ConvertFrom-Json)
}

function Invoke-RecallService([string]$Command) {
    & $serviceCli service $Command --data-dir $dataDir | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Service $Command failed" }
}

function Wait-RecallDevice([string]$Device) {
    $deadline = (Get-Date).AddMinutes(5)
    do {
        $state = (Get-RecallService).semantic
        if ($state.state -eq 'ready') {
            if ($state.device -ne $Device) { throw "Unexpected sidecar device $($state.device)" }
            if ($Device -eq 'cuda' -and (-not $state.judge_loaded -or $state.judge_profile -ne 'instinct-2b-int8')) {
                throw 'Original judge did not recover'
            }
            Write-Output "SIDECAR READY $Device"
            return
        }
        Start-Sleep -Seconds 5
    } while ((Get-Date) -lt $deadline)
    throw "Sidecar timeout on $Device"
}

if ($Action -eq 'Verify') {
    foreach ($size in @('0.6b','2b')) { Invoke-RecallStage -Options @('verify',$size) }
    Write-Output 'HANDOFF OK'
    return
}
if ($Action -eq 'Check') {
    Invoke-RecallStage -Options @('check')
    # Original output directories already exist on the training host. Check the recipes read-only.
    foreach ($size in @('0.6b','2b')) { Invoke-RecallStage -Options @('preflight',$size) }
    Write-Output 'CHECK OK'
    return
}

$initial = Get-RecallService
$restore = $initial.service.running -and $initial.semantic.enabled
if ($restore -and ($initial.semantic.device -ne 'cuda' -or $initial.semantic.state -ne 'ready' -or
    -not $initial.semantic.judge_loaded -or $initial.semantic.judge_profile -ne 'instinct-2b-int8')) {
    throw 'Unexpected service state. No service changed.'
}
try {
    if ($restore) {
        # Clients may restart a stopped service. Scope CPU visibility to its temporary process only.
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
    foreach ($size in @('0.6b','2b')) {
        Write-Output "START $size"
        Invoke-RecallStage -Options @('train',$size,'--confirmed')
    }
} finally {
    if ($restore) {
        Invoke-RecallService stop
        Invoke-RecallService start
        Wait-RecallDevice cuda
    }
}
Write-Output 'TRAINING COMPLETE'
