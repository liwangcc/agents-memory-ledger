# Exclusive, offline measurements. No resume and no retry. Stop the installed service if a client wakes it.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Script, [string[]]$Options=@())
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../../..").Path
$cli = Join-Path $env:LOCALAPPDATA 'Programs\AgentsMemoryLedger\venv\Scripts\agents-memory-ledger.exe'
$dataDir = Join-Path $env:LOCALAPPDATA 'AgentsMemoryLedger\standalone'
$log = Join-Path $PSScriptRoot ("work/$Script-" + ($Options -join '-') + ".log")
if (Test-Path $log) { throw "Preserve $log" }

function Stop-LedgerIfRestarted {
    $running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -like "*-m agents_memory_ledger service run --data-dir $dataDir*" }
    if ($running) {
        & $cli service stop --data-dir $dataDir | Out-Null
        if ($LASTEXITCODE) { throw 'Cannot stop the daily service' }
    }
}

function Test-LedgerDevice {
    $windows = @(nvidia-smi | Select-String '\s+(\d+)\s+C\s+' | ForEach-Object { $_.Matches[0].Groups[1].Value })
    $linux = @(wsl.exe -d Ubuntu -u root --exec /usr/lib/wsl/lib/nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>$null |
        Where-Object {$_ -match '^\d+$'})
    $own = @()
    if (Test-Path $log) {
        $start = Get-Content -LiteralPath $log -First 12
        foreach ($processId in $linux) {
            if ($start | Select-String " pid $processId$") { $own += $processId }
        }
    }
    if ($windows.Count -or $linux.Count -gt $own.Count -or $own.Count -gt 1) {
        foreach ($processId in $own) {
            wsl.exe -d Ubuntu -u root --exec kill -TERM $processId 2>$null
        }
        throw "GPU busy. Windows $windows WSL $linux"
    }
}

Stop-LedgerIfRestarted
Start-Sleep -Seconds 4
Test-LedgerDevice
$job = Start-ThreadJob -ArgumentList $root,$Script,$Options,$log -ScriptBlock {
    param($root,$scriptName,$options,$log)
    Set-Location -LiteralPath $root
    & wsl.exe -d Ubuntu -u root --exec bash training/runs/group-20261220/run.sh $scriptName @options 2>&1 |
        Out-File -FilePath $log -Encoding utf8
    $LASTEXITCODE
}
while ($job.State -in @('NotStarted','Running')) {
    Start-Sleep -Seconds 15
    Stop-LedgerIfRestarted
    Test-LedgerDevice
}
$code = Receive-Job -Job $job -Wait -AutoRemoveJob
Get-Content -LiteralPath $log -Tail 6
if ($code -ne 0) { throw "STOP $Script $Options ($code)" }
