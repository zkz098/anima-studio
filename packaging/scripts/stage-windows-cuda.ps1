param(
    [Parameter(Mandatory = $true)]
    [string]$BinaryPath,

    [Parameter(Mandatory = $true)]
    [string]$LauncherBinaryPath,

    [Parameter(Mandatory = $true)]
    [string]$CudaRoot,

    [Parameter(Mandatory = $true)]
    [string]$CudaVersion,

    [Parameter(Mandatory = $true)]
    [string]$StageDir,

    [Parameter(Mandatory = $true)]
    [string]$RuntimeZipOut,

    [Parameter(Mandatory = $false)]
    [string]$DownloadUrl = "",

    [Parameter(Mandatory = $false)]
    [string]$MetaOut = ""
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $BinaryPath -PathType Leaf)) {
    throw "Desktop binary not found: $BinaryPath"
}
if (-not (Test-Path -LiteralPath $LauncherBinaryPath -PathType Leaf)) {
    throw "Launcher binary not found: $LauncherBinaryPath"
}
if (-not (Test-Path -LiteralPath $CudaRoot -PathType Container)) {
    throw "CUDA root directory not found: $CudaRoot"
}

if (Test-Path -LiteralPath $StageDir) {
    Remove-Item -LiteralPath $StageDir -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

$destDesktop = Join-Path $StageDir "anima-desktop.exe"
$destLauncher = Join-Path $StageDir "anima-studio.exe"
Copy-Item -LiteralPath $BinaryPath -Destination $destDesktop -Force
Copy-Item -LiteralPath $LauncherBinaryPath -Destination $destLauncher -Force

$dllPatterns = @(
    "cudart64_*.dll",
    "cublasLt64_*.dll",
    "cublas64_*.dll",
    "curand64_*.dll",
    "nvrtc64_*.dll",
    "nvrtc-builtins64_*.dll",
    "nvJitLink_*.dll",
    "nvfatbin_*.dll"
)

$searchDirs = @(
    (Join-Path $CudaRoot "bin"),
    (Join-Path $CudaRoot "bin\x64")
) | Where-Object { Test-Path -LiteralPath $_ -PathType Container }

$tmpRuntimeDir = Join-Path ([System.IO.Path]::GetTempPath()) ("anima-cuda-rt-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmpRuntimeDir | Out-Null

try {
    $copiedNames = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    $dllNames = [System.Collections.Generic.List[string]]::new()

    foreach ($dir in $searchDirs) {
        foreach ($pattern in $dllPatterns) {
            $matches = Get-ChildItem -LiteralPath $dir -Filter $pattern -File -ErrorAction SilentlyContinue
            foreach ($file in $matches) {
                if ($copiedNames.Add($file.Name)) {
                    Copy-Item -LiteralPath $file.FullName -Destination (Join-Path $tmpRuntimeDir $file.Name) -Force
                    $dllNames.Add($file.Name)
                }
            }
        }
    }

    $dllNames.Sort([System.StringComparer]::OrdinalIgnoreCase)
    $hasCudart = @($dllNames | Where-Object { $_ -like "cudart64_*.dll" }).Count -gt 0
    if (-not $hasCudart) {
        throw "Required CUDA runtime DLL not found (cudart64_*.dll) under: $($searchDirs -join ', ')"
    }
    $hasCublasLt = @($dllNames | Where-Object { $_ -like "cublasLt64_*.dll" }).Count -gt 0
    if (-not $hasCublasLt) {
        throw "Required CUDA runtime DLL not found (cublasLt64_*.dll) under: $($searchDirs -join ', ')"
    }

    $zipParent = Split-Path -Parent $RuntimeZipOut
    if (-not [string]::IsNullOrWhiteSpace($zipParent)) {
        New-Item -ItemType Directory -Force -Path $zipParent | Out-Null
    }
    if (Test-Path -LiteralPath $RuntimeZipOut) {
        Remove-Item -LiteralPath $RuntimeZipOut -Force
    }
    Compress-Archive -Path (Join-Path $tmpRuntimeDir "*.dll") -DestinationPath $RuntimeZipOut -CompressionLevel Optimal
} finally {
    if (Test-Path -LiteralPath $tmpRuntimeDir) {
        Remove-Item -LiteralPath $tmpRuntimeDir -Recurse -Force
    }
}

$sha256 = (Get-FileHash -LiteralPath $RuntimeZipOut -Algorithm SHA256).Hash.ToLowerInvariant()
$archiveName = Split-Path -Leaf $RuntimeZipOut
$dllArray = @($dllNames)

$manifestObj = [ordered]@{
    cuda_version  = $CudaVersion
    archive_name  = $archiveName
    download_url  = $DownloadUrl
    sha256        = $sha256
    required_dlls = $dllArray
}
$manifestJson = $manifestObj | ConvertTo-Json -Depth 4
$manifestPath = Join-Path $StageDir "cuda-runtime.json"
[System.IO.File]::WriteAllText($manifestPath, $manifestJson + "`n", [System.Text.UTF8Encoding]::new($false))

if (-not [string]::IsNullOrWhiteSpace($MetaOut)) {
    $metaParent = Split-Path -Parent $MetaOut
    if (-not [string]::IsNullOrWhiteSpace($metaParent)) {
        New-Item -ItemType Directory -Force -Path $metaParent | Out-Null
    }
    $metaObj = [ordered]@{
        cuda_version            = $CudaVersion
        archive_name            = $archiveName
        download_url            = $DownloadUrl
        sha256                  = $sha256
        required_dlls_semicolon = ($dllArray -join ";")
    }
    [System.IO.File]::WriteAllText($MetaOut, ($metaObj | ConvertTo-Json -Depth 4) + "`n", [System.Text.UTF8Encoding]::new($false))
}

Write-Host "Staged files in ${StageDir}:"
Get-ChildItem -LiteralPath $StageDir -File | Sort-Object Name | ForEach-Object {
    $sizeMb = [Math]::Round($_.Length / 1MB, 2)
    Write-Host ("  - {0} ({1} MB)" -f $_.Name, $sizeMb)
}

$zipSizeMb = [Math]::Round((Get-Item -LiteralPath $RuntimeZipOut).Length / 1MB, 2)
Write-Host ("Built CUDA runtime archive: {0} ({1} MB, sha256={2})" -f $RuntimeZipOut, $zipSizeMb, $sha256)
Write-Host ("Required DLLs ({0}): {1}" -f $dllArray.Count, ($dllArray -join ", "))
