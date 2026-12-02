# TEMPORARY (nvcc parallelism experiment): samples memory, CPU and compiler process counts while a build runs.
#
#   par_sampler.ps1 -Mode start    # starts the sampler in a second process
#   par_sampler.ps1 -Mode stop     # stops it, prints a PARSUMMARY line and the samples
Param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("start", "run", "stop")]
    [string]$Mode,
    [int]$ParentId = 0,
    [int]$Interval = 5
)

$ErrorActionPreference = "Stop"
$log = Join-Path $env:TEMP "par_sampler.log"
$pid_file = Join-Path $env:TEMP "par_sampler.pid"

if ($Mode -eq "start") {
    Set-Content -Path $log -Value "PARSAMPLER start"
    $run_args = @("-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", "`"$PSCommandPath`"", "-Mode", "run", "-ParentId", "$PID")
    $proc = Start-Process -FilePath "powershell" -ArgumentList $run_args -PassThru -NoNewWindow
    Set-Content -Path $pid_file -Value $proc.Id
    return
}

if ($Mode -eq "run") {
    $ErrorActionPreference = "Continue"
    # The loop ends with the build process, so a missed stop cannot leave the sampler behind.
    while (Get-Process -Id $ParentId -ErrorAction SilentlyContinue) {
        try {
            $os = Get-CimInstance Win32_OperatingSystem -ErrorAction Stop
            $cpu = 0
            try {
                $cpu = (Get-CimInstance Win32_Processor -ErrorAction Stop | Measure-Object -Property LoadPercentage -Average).Average
            } catch {
            }
            $procs = @(Get-Process -Name 'cicc', 'cl', 'ptxas', 'cudafe++', 'nvcc' -ErrorAction SilentlyContinue)
            $cicc = @($procs | Where-Object { $_.ProcessName -eq 'cicc' })
            $cl = @($procs | Where-Object { $_.ProcessName -eq 'cl' })
            $ws = ($procs | Measure-Object -Property WorkingSet64 -Sum).Sum
            $vals = @(
                [DateTimeOffset]::UtcNow.ToUnixTimeSeconds(),
                $os.TotalVisibleMemorySize,
                $os.FreePhysicalMemory,
                $os.TotalVirtualMemorySize,
                $os.FreeVirtualMemory,
                [int]$cpu,
                $cicc.Count,
                $cl.Count,
                [long]($ws / 1024)
            )
            $line = "PARSAMPLE t={0} total_kb={1} free_kb={2} commit_total_kb={3} commit_free_kb={4} cpu_pct={5} cicc={6} cl={7} compilers_ws_kb={8}" -f $vals
            Add-Content -Path $log -Value $line
        } catch {
            Add-Content -Path $log -Value "PARSAMPLEERR $_"
        }
        Start-Sleep -Seconds $Interval
    }
    return
}

Stop-Process -Id ([int](Get-Content $pid_file)) -Force -ErrorAction SilentlyContinue

$rows = @(Get-Content $log | Where-Object { $_ -match '^PARSAMPLE ' } | ForEach-Object {
    $row = @{}
    foreach ($tok in $_.Split(' ')) {
        $kv = $tok.Split('=')
        if ($kv.Count -eq 2) {
            $row[$kv[0]] = [double]$kv[1]
        }
    }
    $row
})
if ($rows.Count -eq 0) {
    Write-Host "PARSAMPLER: no samples"
    Get-Content $log | Select-Object -First 5 | ForEach-Object { Write-Host $_ }
    return
}

$used = ($rows | ForEach-Object { $_['total_kb'] - $_['free_kb'] } | Measure-Object -Maximum).Maximum
$commit = ($rows | ForEach-Object { $_['commit_total_kb'] - $_['commit_free_kb'] } | Measure-Object -Maximum).Maximum
$ws = ($rows | ForEach-Object { $_['compilers_ws_kb'] } | Measure-Object -Maximum).Maximum
$cpu = ($rows | ForEach-Object { $_['cpu_pct'] } | Measure-Object -Average).Average
$cicc = ($rows | ForEach-Object { $_['cicc'] } | Measure-Object -Maximum).Maximum
$cl = ($rows | ForEach-Object { $_['cl'] } | Measure-Object -Maximum).Maximum
$ncpu = [int]$env:NUMBER_OF_PROCESSORS
$last = $rows[-1]
$vals = @(
    ($last['t'] - $rows[0]['t']),
    $rows.Count,
    $ncpu,
    ($cpu / 100 * $ncpu),
    ($used / 1MB),
    ($last['total_kb'] / 1MB),
    ($commit / 1MB),
    ($last['commit_total_kb'] / 1MB),
    ($ws / 1MB),
    $cicc,
    $cl
)
Write-Host ("PARSUMMARY seconds={0} samples={1} ncpu={2} avg_busy_cpus={3:F1} peak_used_gib={4:F1} total_gib={5:F1} peak_commit_gib={6:F1} commit_limit_gib={7:F1} peak_compilers_ws_gib={8:F1} max_cicc={9} max_cl={10}" -f $vals)
Write-Host "::group::PARSAMPLE lines"
Get-Content $log | ForEach-Object { Write-Host $_ }
Write-Host "::endgroup::"
