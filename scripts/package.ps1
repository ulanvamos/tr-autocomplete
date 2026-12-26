# Builds dist\TRFlow-v<version>-win64.zip from a release build and the Tier-1 model, and the
# single-file installer dist\TRFlow-v<version>-Kurulum.exe that carries the same zip.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\package.ps1 [-SkipBuild]
param([switch]$SkipBuild)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Push-Location $root
try {
    $version = [regex]::Match((Get-Content Cargo.toml -Raw), '(?m)^version = "([^"]+)"').Groups[1].Value
    if (-not $version) { throw 'Version not found in Cargo.toml' }

    # The program must not carry the folders of the computer it was built on, and with them the
    # name of the user. The last prefix that fits counts. Added to the flags in .cargo\config.toml.
    $rustHost = [regex]::Match((rustc -vV | Out-String), '(?m)^host: (\S+)').Groups[1].Value
    $cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $env:USERPROFILE '.cargo' }
    $remap = "$env:USERPROFILE=home", "$cargoHome=cargo", "$cargoHome\registry\src=crates.io", "$root=trflow" |
        ForEach-Object { "'--remap-path-prefix=$_'" }
    $flags = "target.$rustHost.rustflags=[$($remap -join ',')]"

    # Stops if the folder of the user is still in a finished program.
    function Assert-NoUserFolder([string]$file) {
        $latin1 = [Text.Encoding]::GetEncoding(28591)
        $content = $latin1.GetString([IO.File]::ReadAllBytes($file))
        foreach ($folder in $env:USERPROFILE, $env:USERPROFILE.Replace('\', '/')) {
            foreach ($encoding in [Text.Encoding]::UTF8, [Text.Encoding]::Unicode) {
                $wanted = $latin1.GetString($encoding.GetBytes($folder))
                if ($content.IndexOf($wanted, [StringComparison]::OrdinalIgnoreCase) -ge 0) {
                    throw "$file contains the folder of the user. Build it with this script, without -SkipBuild."
                }
            }
        }
    }

    if (-not $SkipBuild) {
        cargo build --release --locked --config $flags -p daemon
        if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
    }
    Assert-NoUserFolder "$root\target\release\TRFlow.exe"

    $modelFiles = 'tr_lexicon.fst', 'tr_ascii.fst', 'tr_ascii_targets.bin', 'tr_ngram.bin'
    foreach ($f in $modelFiles) {
        if (-not (Test-Path "artifacts\model\$f")) { throw "Missing artifacts\model\$f" }
    }

    $builtin = 'artifacts\tier15\trflow-30m-q8_0.gguf'
    if (-not (Test-Path $builtin)) { throw "Missing $builtin" }

    # Staged under target\ so a dist\TRFlow folder in use (with downloaded models) is never touched.
    $stageRoot = Join-Path $root 'target\package'
    $app = Join-Path $stageRoot 'TRFlow'
    if (Test-Path $stageRoot) { Remove-Item $stageRoot -Recurse -Force }
    New-Item -ItemType Directory -Force "$app\artifacts\model" | Out-Null
    Copy-Item 'target\release\TRFlow.exe', 'PRIVACY.md', 'LICENSE', 'NOTICE', 'packaging\README-KULLANIM.txt' $app
    foreach ($f in $modelFiles) { Copy-Item "artifacts\model\$f" "$app\artifacts\model" }

    New-Item -ItemType Directory -Force "$app\artifacts\tier15" | Out-Null
    Copy-Item $builtin "$app\artifacts\tier15"

    New-Item -ItemType Directory -Force dist | Out-Null
    $zip = Join-Path $root "dist\TRFlow-v$version-win64.zip"
    if (Test-Path $zip) { Remove-Item $zip -Force }
    & "$env:SystemRoot\System32\tar.exe" -a -c -f $zip -C $stageRoot TRFlow
    if ($LASTEXITCODE -ne 0) { throw 'Zip failed' }

    $env:TRFLOW_PACKAGE = $zip
    try {
        cargo build --release --locked --config $flags -p setup
        if ($LASTEXITCODE -ne 0) { throw 'Installer build failed' }
    }
    finally { Remove-Item Env:TRFLOW_PACKAGE }
    Assert-NoUserFolder "$root\target\release\TRFlow-Kurulum.exe"
    $setup = Join-Path $root "dist\TRFlow-v$version-Kurulum.exe"
    Copy-Item 'target\release\TRFlow-Kurulum.exe' $setup -Force

    foreach ($file in $zip, $setup) {
        Write-Output "$file"
        Write-Output "SHA-256: $((Get-FileHash $file -Algorithm SHA256).Hash.ToLower())"
    }
}
finally { Pop-Location }
