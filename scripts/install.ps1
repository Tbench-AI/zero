# Copyright 2026 Tbench Inc.
# SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
# One-command Windows installer for standalone native Tbench Zero (`zeroc.exe`).
$ErrorActionPreference = "Stop"

$Repo = "Tbench-AI/zero"
$Version = if ($env:ZERO_VERSION) { $env:ZERO_VERSION } else { "latest" }
$InstallDir = if ($env:ZERO_INSTALL_DIR) { $env:ZERO_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "TbenchZero\bin" }
$Asset = "zeroc-windows-x86_64.zip"
$BaseUrl = if ($Version -eq "latest") {
    "https://github.com/$Repo/releases/latest/download"
} else {
    "https://github.com/$Repo/releases/download/$Version"
}

$Tmp = Join-Path $env:TEMP ("tbench_zero_install_" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $Tmp | Out-Null
try {
    $ZipPath = Join-Path $Tmp $Asset
    $SumsPath = Join-Path $Tmp "SHA256SUMS.txt"
    Write-Host "Downloading $Asset from $BaseUrl ..."
    Invoke-WebRequest -Uri "$BaseUrl/$Asset" -OutFile $ZipPath
    Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumsPath

    $ExpectedLine = Get-Content $SumsPath | Where-Object { $_ -match "\s+$Asset$" } | Select-Object -First 1
    if (-not $ExpectedLine) { throw "Checksum entry missing for $Asset" }
    $Expected = ($ExpectedLine -split "\s+")[0].ToLower()
    $Actual = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLower()
    if ($Actual -ne $Expected) { throw "SHA-256 mismatch (expected $Expected, got $Actual)" }

    Expand-Archive -Path $ZipPath -DestinationPath $Tmp -Force
    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    Copy-Item (Join-Path $Tmp "zeroc-windows-x86_64\zeroc.exe") (Join-Path $InstallDir "zeroc.exe") -Force
    Copy-Item -Recurse (Join-Path $Tmp "zeroc-windows-x86_64\runtime") (Join-Path $InstallDir "runtime") -Force

    Write-Host "Installed zeroc.exe -> $InstallDir\zeroc.exe (SHA-256 verified)"
    & (Join-Path $InstallDir "zeroc.exe") version
    Write-Host "Add $InstallDir to your PATH, then run: zeroc check <kernel.zero> --target all"
} finally {
    Remove-Item -Recurse -Force $Tmp -ErrorAction SilentlyContinue
}
