param([int]$Runner,[string]$Tag,[string]$OutputFolder)
$ErrorActionPreference="Stop"
$csv=Join-Path $OutputFolder "$Tag.memory.csv"
$watch=[System.Diagnostics.Stopwatch]::StartNew()
while (Get-Process -Id $Runner -ErrorAction SilentlyContinue) {
    $tree = Get-CimInstance Win32_Process -Filter "Name='python.exe'"
    $svc = @($tree | Where-Object { $_.ParentProcessId -eq $Runner } | Select-Object -ExpandProperty ProcessId)
    $gpu = @($tree | Where-Object { $_.ParentProcessId -in $svc } | Select-Object -ExpandProperty ProcessId)
    foreach($id in $gpu){
        $entries=Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory -Filter "Name LIKE 'pid_${id}_%'"
        foreach($entry in $entries){
            if($entry.Name -notlike "pid_${id}_*"){continue}
            [PSCustomObject]@{ms=$watch.ElapsedMilliseconds;process=$id;dedicated=$entry.DedicatedUsage;shared=$entry.SharedUsage} | Export-Csv -LiteralPath $csv -Append
        }
    }
    Start-Sleep -Milliseconds 400
}
