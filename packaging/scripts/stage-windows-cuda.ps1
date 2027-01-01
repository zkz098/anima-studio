param(
    [Parameter(Mandatory = $true)]
    [string]$BinaryPath,

    [Parameter(Mandatory = $false)]
    [string]$CudaRoot = "",

    [Parameter(Mandatory = $true)]
    [string]$StageDir,

    [switch]$SkipCudaDlls
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $BinaryPath -PathType Leaf)) {
    throw "Binary not found: $BinaryPath"
}

if (-not $SkipCudaDlls) {
    if ([string]::IsNullOrWhiteSpace($CudaRoot) -or -not (Test-Path -LiteralPath $CudaRoot -PathType Container)) {
        throw "CUDA root directory not found: $CudaRoot"
    }
}

if (Test-Path -LiteralPath $StageDir) {
    Remove-Item -LiteralPath $StageDir -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

$destBinary = Join-Path $StageDir "anima-desktop.exe"
Copy-Item -LiteralPath $BinaryPath -Destination $destBinary -Force

if ($SkipCudaDlls) {
    $channelFile = Join-Path $StageDir "install-channel.txt"
    [System.IO.File]::WriteAllText($channelFile, "nocuda`n", [System.Text.UTF8Encoding]::new($false))
} else {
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

    $copiedNames = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)

    foreach ($dir in $searchDirs) {
        foreach ($pattern in $dllPatterns) {
            $matches = Get-ChildItem -LiteralPath $dir -Filter $pattern -File -ErrorAction SilentlyContinue
            foreach ($file in $matches) {
                if ($copiedNames.Add($file.Name)) {
                    Copy-Item -LiteralPath $file.FullName -Destination (Join-Path $StageDir $file.Name) -Force
                }
            }
        }
    }
}

Write-Host "Staged files in ${StageDir}:"
$stagedFiles = Get-ChildItem -LiteralPath $StageDir -File | Sort-Object Name
foreach ($f in $stagedFiles) {
    $sizeMb = [Math]::Round($f.Length / 1MB, 2)
    Write-Host ("  - {0} ({1} MB)" -f $f.Name, $sizeMb)
}

if (-not (Test-Path -LiteralPath $destBinary -PathType Leaf)) {
    throw "Required staged binary missing: anima-desktop.exe"
}

if (-not $SkipCudaDlls) {
    $hasCudart = @($stagedFiles | Where-Object { $_.Name -like "cudart64_*.dll" }).Count -gt 0
    if (-not $hasCudart) {
        throw "Required CUDA runtime DLL not found (cudart64_*.dll) under: $($searchDirs -join ', ')"
    }

    $hasCublasLt = @($stagedFiles | Where-Object { $_.Name -like "cublasLt64_*.dll" }).Count -gt 0
    if (-not $hasCublasLt) {
        throw "Required CUDA runtime DLL not found (cublasLt64_*.dll) under: $($searchDirs -join ', ')"
    }
}
