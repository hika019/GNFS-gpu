param(
    [Parameter(Mandatory=$true)][string]$Binary,
    [Parameter(Mandatory=$true)][string]$Output
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Output) { throw "Output already exists: $Output" }
$folder = New-Item -ItemType Directory -Path $Output
$binaryPath = (Resolve-Path -LiteralPath $Binary).Path
$poly = (Resolve-Path -LiteralPath 'polys/rsa129.poly').Path
$env:GNFS_PROFILE = $null
$env:GNFS_ENTRY_CACHE_MIB = $null
$env:GNFS_KERNEL_TIMING = '0'
$env:CUDA_CACHE_DISABLE = '1'
$env:GNFS_NVRTC_CACHE = Join-Path (Get-Location).Path 'out/step5d/warm-cache'
$ncu = 'C:/Program Files/NVIDIA Corporation/Nsight Compute 2026.3.1/ncu.bat'
$metrics = 'gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,launch__registers_per_thread,launch__grid_size,sm__warps_active.avg.pct_of_peak_sustained_active'
& $ncu --clock-control none --kernel-name 'regex:^bucket_walk$' --launch-count 6 --metrics $metrics --csv $binaryPath `
    114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541 `
    --poly-file $poly --B 6000000 --lp 268435456 --k 2 --width 8192 --height 4096 `
    --q-min 1000000 --q-max 1003000 --q-tiles 8 --tiles 3 --gpu-inflight 1 `
    --relation-dir (Join-Path $folder.FullName 'rels') `
    1> (Join-Path $folder.FullName 'metrics.csv') 2> (Join-Path $folder.FullName 'stderr.log')
if ($LASTEXITCODE -ne 0) { throw "ncu failed: $Output" }
Write-Output "ncu completed: $Output"
