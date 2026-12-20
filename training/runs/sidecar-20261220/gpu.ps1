# Run one isolated WSL measurement and sample GPU memory from the Windows host.
param([Parameter(Mandatory)][ValidateSet("hs","bf16","int8","int8-hs","bf16-hs","reference")][string]$Group,
      [string[]]$Options=@())
$ErrorActionPreference = 'Stop'
$work = Join-Path $PSScriptRoot 'work'
$log = Join-Path $work "$Group.log"
$root = (Resolve-Path "$PSScriptRoot/../../..").Path
$probe = $Group -eq 'reference'

function Get-LedgerCompute {
    $windows = @(nvidia-smi | Select-String '\s+(\d+)\s+C\s+' | ForEach-Object { $_.Matches[0].Groups[1].Value })
    $linux = @(wsl.exe -d Ubuntu -u root --exec /usr/lib/wsl/lib/nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>$null |
        Where-Object {$_ -match '^\d+$'})
    $own = @()
    foreach ($processId in $linux) {
        if (!$probe -and (Test-Path -LiteralPath $log) -and
            (Get-Content -LiteralPath $log -TotalCount 6 | Select-String "^WSL measurement $Group pid $processId$")) {
            $own += $processId
            continue
        }
        $cmdline = wsl.exe -d Ubuntu -u root --exec ps -p $processId -o args= 2>$null
        if (!$cmdline -and !(wsl.exe -d Ubuntu -u root --exec /usr/lib/wsl/lib/nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>$null |
                Where-Object { $_ -eq "$processId" })) {
            # The child can exit between nvidia-smi and ps. Never signal a stale PID.
            $linux = @($linux | Where-Object { $_ -ne $processId })
            continue
        }
        if ($cmdline -match 'sidecar-20261220/(reference|bench)\.py ' -and
            (($probe -and $cmdline -match 'reference\.py int8 base') -or (!$probe -and $cmdline -match "bench\.py $Group( |$)"))) {
            $own += $processId
        }
    }
    if ($windows.Count -or ($linux.Count -gt $own.Count) -or ($own.Count -gt 1)) {
        foreach ($processId in $own) {
            wsl.exe -d Ubuntu -u root --exec kill -TERM $processId 2>$null
        }
        throw "Other GPU activity. Windows $windows WSL $linux"
    }
    return $own.Count
}

if ($probe) {
    while ((Get-LedgerCompute) -eq 1) { Start-Sleep -Seconds 20 }
    return
}
if ((Get-LedgerCompute) -ne 0) { throw 'GPU not idle' }
$before = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
$peak = $before
$dedicated = 0
$job = Start-ThreadJob -ArgumentList $root,$Group,$Options,$log -ScriptBlock {
    param($root,$group,$options,$log)
    Set-Location -LiteralPath $root
    & wsl.exe -d Ubuntu -u root --exec bash training/runs/pipeline-20261219/run.sh ../sidecar-20261220/bench $group @options 2>&1 |
        Out-File -FilePath $log -Encoding utf8
    $LASTEXITCODE
}
while ($job.State -in @('NotStarted','Running')) {
    $count = Get-LedgerCompute
    if ($count -and ($Options -contains '--measure')) {
        $total = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
        $peak = [math]::Max($total,$peak)
        $vms = @((Get-Process -Name vmwp).Id)
        $samples = (Get-Counter -Counter '\GPU Process Memory(*)\Dedicated Usage' -MaxSamples 1 -ErrorAction SilentlyContinue).CounterSamples
        foreach ($sample in $samples) {
            if ($sample.InstanceName -match '^pid_(\d+)_' -and ($vms -contains [int]$Matches[1])) {
                $dedicated = [math]::Max([double]$dedicated, $sample.CookedValue / 1MB)
            }
        }
        Start-Sleep -Seconds 3
    } else {
        Start-Sleep -Seconds 8
    }
}
$code = Receive-Job -Job $job -Wait -AutoRemoveJob
Get-Content -LiteralPath $log -Tail 8
if ($code -ne 0) { throw "Bench failed $Group ($code)" }
if ($Options -contains '--measure') {
    $stats = @{before_mib=$before; peak_mib=$peak; delta_mib=$peak-$before; wsl_dedicated_mib=$dedicated}
    $stats | ConvertTo-Json | Set-Content -Encoding utf8NoBOM "$root/results/sidecar-20261220/$Group-host.json"
    $stats
}
