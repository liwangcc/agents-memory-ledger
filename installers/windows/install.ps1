<#
.SYNOPSIS
Installs Agents' Memory Ledger (agents-memory-ledger) for the current user: a Python environment of its own, the program in it, and an
`agents-memory-ledger` command on the user's PATH. Nothing is installed system-wide and no data directory is touched.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File installers\windows\install.ps1
From a checkout: installs the program this script belongs to.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File install.ps1 -Source C:\Downloads\agents_memory_ledger-0.1.0-py3-none-any.whl
From a wheel, a source directory, or anything `pip install` accepts.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File install.ps1 -Uninstall
Removes the program and its PATH entry. The data directory (the fact store) stays.
#>
param(
    [string]$Source = $env:AGENTS_MEMORY_LEDGER_SOURCE,
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "Programs\AgentsMemoryLedger"),
    [switch]$NoPath,
    [switch]$Uninstall
)
$ErrorActionPreference = "Stop"
$bin = Join-Path $InstallDir "bin"

function Set-UserPath([bool]$Present) {
    $parts = @(([Environment]::GetEnvironmentVariable("Path", "User") -split ";") | Where-Object { $_ -and $_ -ne $bin })
    if ($Present) { $parts += $bin }
    [Environment]::SetEnvironmentVariable("Path", ($parts -join ";"), "User")
}

if ($Uninstall) {
    $cli = Join-Path $InstallDir "venv\Scripts\agents-memory-ledger.exe"
    if (Test-Path -LiteralPath $cli) { & $cli service stop | Out-Null }  # the default data directory's service
    if (Test-Path -LiteralPath $InstallDir) { Remove-Item -LiteralPath $InstallDir -Recurse -Force }
    if (-not $NoPath) { Set-UserPath $false }
    Write-Output "Agents' Memory Ledger was removed from $InstallDir. Your data directory was not touched."
    Write-Output "Registered adapters stay until you run 'agents-memory-ledger agents remove codex|hermes' before uninstalling."
    exit 0
}

if (-not $Source) {
    $checkout = if ($PSScriptRoot) { Join-Path $PSScriptRoot "..\.." } else { "" }
    if ($checkout -and (Test-Path -LiteralPath (Join-Path $checkout "pyproject.toml"))) {
        $Source = (Resolve-Path -LiteralPath $checkout).Path
    } else {
        throw "Name what to install: -Source <wheel, source directory or pip requirement> (or set AGENTS_MEMORY_LEDGER_SOURCE)."
    }
}

$python = $null
foreach ($candidate in @(@("py", "-3"), @("python"), @("python3"))) {
    try {
        $rest = @($candidate | Select-Object -Skip 1)
        $found = & $candidate[0] @rest -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($LASTEXITCODE -eq 0 -and [version]$found -ge [version]"3.11") { $python = $candidate; break }
    } catch { }
}
if (-not $python) {
    throw "Python 3.11 or newer was not found. Install it from https://www.python.org/downloads/ and run this again."
}

$venv = Join-Path $InstallDir "venv"
$cli = Join-Path $venv "Scripts\agents-memory-ledger.exe"
$upgrade = Test-Path -LiteralPath $cli
if (-not (Test-Path -LiteralPath (Join-Path $venv "Scripts\python.exe"))) {
    $rest = @($python | Select-Object -Skip 1)
    & $python[0] @rest -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw "The Python environment could not be created in $venv." }
}
$staging = $null
try {
    $local = Test-Path -LiteralPath $Source
    if ($local -and (Test-Path -LiteralPath (Join-Path $Source "src\agents_memory_ledger\__init__.py"))) {
        # setuptools reuses build/lib from earlier builds, including modules this checkout has deleted.
        $tempRoot = [IO.Path]::GetFullPath([IO.Path]::GetTempPath())
        $staging = Join-Path $tempRoot ("ledger-install-" + [guid]::NewGuid().ToString("N"))
        New-Item -ItemType Directory -Path (Join-Path $staging "src") -Force | Out-Null
        foreach ($name in @("pyproject.toml", "LICENSE", "NOTICE", "README.md")) {
            Copy-Item -LiteralPath (Join-Path $Source $name) -Destination $staging
        }
        Copy-Item -LiteralPath (Join-Path $Source "src\agents_memory_ledger") -Destination (Join-Path $staging "src") -Recurse
        $target = "$staging[mcp]"
    } else {
        $target = if ($local) { "$Source[mcp]" } else { $Source }
    }
    & (Join-Path $venv "Scripts\python.exe") -m pip install --upgrade --disable-pip-version-check $target
    if ($LASTEXITCODE -ne 0) { throw "pip could not install $Source. Nothing was added to PATH." }
} finally {
    if ($staging -and (Test-Path -LiteralPath $staging)) {
        $resolved = (Resolve-Path -LiteralPath $staging).Path
        if ((Split-Path -Parent $resolved) -eq $tempRoot.TrimEnd('\') -and
                (Split-Path -Leaf $resolved) -match '^ledger-install-[0-9a-f]{32}$') {
            Remove-Item -LiteralPath $resolved -Recurse -Force
        }
    }
}

# An upgrade: a running service still holds the old program. Stopped, the next agent that needs it starts the new one.
# shortcut: the default data directory's service; one run with --data-dir is stopped with `service stop --data-dir`
if ($upgrade) {
    $stopped = (& $cli service stop | Out-String) | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "The memory service still runs the old program. Run: agents-memory-ledger service stop"
    } elseif ($stopped.was_running) {
        Write-Output "The running memory service was stopped; the next agent that needs it starts the new program."
    }
}

New-Item -ItemType Directory -Force -Path $bin | Out-Null
Set-Content -LiteralPath (Join-Path $bin "agents-memory-ledger.cmd") -Encoding ASCII -Value @(
    "@echo off",
    '"%~dp0..\venv\Scripts\agents-memory-ledger.exe" %*'
)
if (-not $NoPath) { Set-UserPath $true }

$version = & $cli --version
Write-Output "Agents' Memory Ledger $version is installed in $InstallDir."
if ($NoPath) { Write-Output "Command: $(Join-Path $bin 'agents-memory-ledger.cmd')" }
else { Write-Output "Open a new terminal so that 'agents-memory-ledger' is found, then:" }
Write-Output "  agents-memory-ledger setup --semantic-python <py> --embedding-model <bge-m3> --reranker-model <qwen3-base> --reranker-adapter models\recall-lora\adapter.safetensors --reminder-adapter models\keep-lora   recommended full stack (~2.5 GiB VRAM)"
Write-Output "  agents-memory-ledger setup                           lexical-only fallback (no model download)"
Write-Output "  agents-memory-ledger setup --from-hermes <profile>   bring an existing Hermes store and its settings"
Write-Output "  agents-memory-ledger doctor                          verify models, hooks and what is left to do"
