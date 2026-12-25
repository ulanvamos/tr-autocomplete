# Builds dist\TRFlow-v<version>-win64.zip from a release build and the Tier-1 model.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\package.ps1 [-SkipBuild]
param([switch]$SkipBuild)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Push-Location $root
try {
    $version = [regex]::Match((Get-Content Cargo.toml -Raw), '(?m)^version = "([^"]+)"').Groups[1].Value
    if (-not $version) { throw 'Version not found in Cargo.toml' }

    if (-not $SkipBuild) {
        cargo build --release --locked -p daemon
        if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
    }

    $modelFiles = 'tr_lexicon.fst', 'tr_ascii.fst', 'tr_ascii_targets.bin', 'tr_ngram.bin'
    foreach ($f in $modelFiles) {
        if (-not (Test-Path "artifacts\model\$f")) { throw "Missing artifacts\model\$f" }
    }

    # Staged under target\ so a dist\TRFlow folder in use (with downloaded models) is never touched.
    $stageRoot = Join-Path $root 'target\package'
    $app = Join-Path $stageRoot 'TRFlow'
    if (Test-Path $stageRoot) { Remove-Item $stageRoot -Recurse -Force }
    New-Item -ItemType Directory -Force "$app\artifacts\model" | Out-Null
    Copy-Item 'target\release\TRFlow.exe', 'PRIVACY.md', 'LICENSE', 'packaging\README-KULLANIM.txt' $app
    foreach ($f in $modelFiles) { Copy-Item "artifacts\model\$f" "$app\artifacts\model" }

    New-Item -ItemType Directory -Force dist | Out-Null
    $zip = Join-Path $root "dist\TRFlow-v$version-win64.zip"
    if (Test-Path $zip) { Remove-Item $zip -Force }
    & "$env:SystemRoot\System32\tar.exe" -a -c -f $zip -C $stageRoot TRFlow
    if ($LASTEXITCODE -ne 0) { throw 'Zip failed' }

    $hash = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
    Write-Output "$zip"
    Write-Output "SHA-256: $hash"
}
finally { Pop-Location }
