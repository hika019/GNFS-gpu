param(
    [Parameter(Mandatory=$true)][string]$StartUtc,
    [Parameter(Mandatory=$true)][string]$OutFile
)
$ErrorActionPreference = 'Stop'
$begin = [DateTimeOffset]::Parse($StartUtc)
$end = [DateTimeOffset]::UtcNow
$report = @{available=$false; start_utc=$begin.ToString('o'); end_utc=$end.ToString('o'); events=@(); error=$null; truncated=$false}
try {
    $events = @(Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName=@('Display','nvlddmkm'); StartTime=$begin.LocalDateTime; EndTime=$end.LocalDateTime} -MaxEvents 1000 -ErrorAction Stop)
    $report.available = $true
    $report.truncated = $events.Count -ge 1000
    $report.events = @($events | ForEach-Object {
        $message = $null
        try { $message = $_.Message } catch { }
        @{time_utc=$_.TimeCreated.ToUniversalTime().ToString('o'); provider=$_.ProviderName; id=$_.Id; level=$_.Level; message=$message}
    })
} catch {
    if ($_.FullyQualifiedErrorId -like 'NoMatchingEventsFound*') { $report.available = $true }
    else { $report.error = $_.Exception.Message }
}
$report | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $OutFile -Encoding utf8
