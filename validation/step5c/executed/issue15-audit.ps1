param(
    [string]$Binary = 'bazel-bin/gnfs_native.exe',
    [string]$Output = 'out/step5c/issue15-audit',
    [int]$Height = 4096,
    [switch]$All
)
$ErrorActionPreference = 'Stop'
$binaryPath = (Resolve-Path -LiteralPath $Binary).Path
$polyPath = (Resolve-Path -LiteralPath 'polys/rsa129.poly').Path
if (Test-Path -LiteralPath $Output) { throw "Output already exists: $Output" }
$directory = New-Item -ItemType Directory -Path $Output
$relationPath = Join-Path $directory.FullName 'rels'
$stdout = Join-Path $directory.FullName 'stdout.log'
$stderr = Join-Path $directory.FullName 'stderr.log'
$arguments = @(
    '114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541',
    '--poly-file', "`"$polyPath`"", '--B', '6000000', '--lp', '268435456', '--k', '2',
    '--q-min', '1000000', '--q-max', '1003000', '--width', '8192', '--height', "$Height",
    '--q-tiles', '8', '--tiles', '1', '--audit', '--log-every', '1', '--relation-dir', "`"$relationPath`""
)
if ($All) { $arguments += '--all' }
$timer = [Diagnostics.Stopwatch]::StartNew()
$process = Start-Process -FilePath $binaryPath -ArgumentList $arguments -PassThru -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr
$rssPeak = 0L
while (-not $process.HasExited) {
    $process.Refresh()
    $rssPeak = [Math]::Max($rssPeak, $process.PeakWorkingSet64)
    Start-Sleep -Milliseconds 200
}
$process.WaitForExit()
$timer.Stop()
$log = Get-Content -LiteralPath $stderr -Raw
$result = [ordered]@{
    source_base = (git rev-parse HEAD)
    executable_sha256 = (Get-FileHash -LiteralPath $binaryPath -Algorithm SHA256).Hash.ToLowerInvariant()
    arguments = $arguments
    exit_code = $process.ExitCode
    process_wall_seconds = $timer.Elapsed.TotalSeconds
    peak_rss_bytes = $rssPeak
    audit_reference = @([regex]::Matches($log, 'audit_reference chunks=\d+ points_peak=\d+ point_limit=\d+') | ForEach-Object Value)
    gpu_memory = @([regex]::Matches($log, 'gpu_memory[^\r\n]*') | ForEach-Object Value)
    shards = @(Get-ChildItem -LiteralPath $relationPath -Filter 'tile-*.rels' | ForEach-Object {
        @{ name = $_.Name; sha256 = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant() }
    })
}
$json = $result | ConvertTo-Json -Depth 5
$json | Set-Content -LiteralPath (Join-Path $directory.FullName 'result.json') -Encoding utf8
$json
if ($process.ExitCode -ne 0) { throw "Audit failed: $stderr" }
