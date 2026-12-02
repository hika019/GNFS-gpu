param(
    [Parameter(Mandatory=$true)][string]$RunDirectory,
    [Parameter(Mandatory=$true)][string]$DeadlineUtc,
    [switch]$Append
)
$ErrorActionPreference = 'Stop'
$runRoot = (Resolve-Path -LiteralPath $RunDirectory).Path
$deadline = [DateTimeOffset]::Parse($DeadlineUtc)
$path = Join-Path $runRoot 'process-vram.csv'
$writer = [IO.StreamWriter]::new($path, [bool]$Append, [Text.UTF8Encoding]::new($false))
if (-not $Append -or (Get-Item -LiteralPath $path).Length -eq 0) { $writer.WriteLine('timestamp_utc,kind,pid,dedicated_usage_bytes') }
$summary = @{started_utc=[DateTimeOffset]::UtcNow.ToString('o'); samples=0; invalid_samples=0; available=$false; error=$null}
try {
    while ([DateTimeOffset]::UtcNow -lt $deadline) {
        $status = $null
        try { $status = Get-Content -LiteralPath (Join-Path $runRoot 'status.json') -Raw | ConvertFrom-Json } catch { }
        if ($status -and $status.end_utc) { break }
        if (-not $status) { Start-Sleep -Milliseconds 200; continue }
        $owned = @{}
        foreach ($property in $status.active_pids.psobject.Properties) { $owned[[int]$property.Value] = $property.Name }
        # Processes can disappear while PDH expands the wildcard. Ignore only
        # invalid samples, not the whole sample set, and refresh PID ownership
        # after collection so short-lived native workers can still be observed.
        $counters = (Get-Counter -Counter '\GPU Process Memory(*)\Dedicated Usage' -MaxSamples 1 -ErrorAction SilentlyContinue).CounterSamples
        try { $status = Get-Content -LiteralPath (Join-Path $runRoot 'status.json') -Raw | ConvertFrom-Json } catch { }
        foreach ($property in $status.active_pids.psobject.Properties) { $owned[[int]$property.Value] = $property.Name }
        if ($counters) { $summary.available = $true }
        $totals = @{}
        foreach ($sample in $counters) {
            if ($sample.Status -notin @(0,1) -or [double]::IsNaN($sample.CookedValue) -or [double]::IsInfinity($sample.CookedValue)) { $summary.invalid_samples++; continue }
            if ($sample.InstanceName -match '^pid_(\d+)_') {
                $ownerId = [int]$Matches[1]
                if ($owned.ContainsKey($ownerId)) {
                    if (-not $totals.ContainsKey($ownerId)) { $totals[$ownerId] = 0.0 }
                    $totals[$ownerId] += $sample.CookedValue
                }
            }
        }
        $stamp = [DateTimeOffset]::UtcNow.ToString('o')
        foreach ($ownerId in $totals.Keys) {
            $writer.WriteLine("$stamp,$($owned[$ownerId]),$ownerId,$([long]$totals[$ownerId])")
            $summary.samples++
        }
        $writer.Flush()
        $summary | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $runRoot 'process-vram-status.json') -Encoding utf8
        Start-Sleep -Milliseconds 500
    }
} catch {
    $summary.error = $_.Exception.Message
} finally {
    $writer.Dispose()
    $summary.ended_utc = [DateTimeOffset]::UtcNow.ToString('o')
    $summary | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $runRoot 'process-vram-status.json') -Encoding utf8
}
