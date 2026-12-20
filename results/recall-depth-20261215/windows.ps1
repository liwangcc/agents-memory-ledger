param([int]$Window=4, [int]$Limit=3400)
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='4'
$base = Join-Path $PSScriptRoot "memory-4060-8-$Window"
$python = (Get-Command python.exe).Source
$runner = Join-Path $PSScriptRoot 'footprint.py'
$probe = Start-Process -FilePath $python -ArgumentList @('-B','-u',('"' + $runner + '"'),'8',$Window,$Limit) -WindowStyle Hidden -RedirectStandardOutput "$base.stdout.log" -RedirectStandardError "$base.stderr.log" -PassThru
$rows = [System.Collections.Generic.List[object]]::new()
$clock = [System.Diagnostics.Stopwatch]::StartNew()
while (-not $probe.HasExited) {
    $processId = $probe.Id
    $gpu = Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory -Filter "Name LIKE 'pid_${processId}_%'" | Where-Object { $_.Name -like "pid_${processId}_*" }
    foreach ($device in $gpu) {
        $rows.Add([pscustomobject]@{ms=$clock.ElapsedMilliseconds;dedicated=$device.DedicatedUsage;shared=$device.SharedUsage})
    }
    Start-Sleep -Milliseconds 350
}
$probe.WaitForExit()
if ($rows.Count -gt 0) {
    $rows | Export-Csv -LiteralPath "$base.csv" -NoTypeInformation -Encoding utf8
    $rows | Sort-Object -Property dedicated -Descending | Select-Object -First 3
}
exit $probe.ExitCode
