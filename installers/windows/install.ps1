<#
.SYNOPSIS
Installs Agents' Memory Ledger (agents-memory-ledger) for the current user: a Python environment of its own, the program in it, and an
`agents-memory-ledger` command on the user's PATH. Nothing is installed system-wide and no data directory is touched.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File installers\windows\install.ps1 -Full
Recommended: installs Ledger, creates the model Python environment, downloads BGE-M3, and on CUDA GPUs a pinned reranker with the bundled LoRAs: Instinct 2B INT8 when every GPU has native BF16 (RTX 30 series or newer) and 4 GB, Qwen3-Reranker-0.6B otherwise (it also carries the saving reminder in both cases). Verifies semantic recall. Add -HfMirror in mainland China.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File installers\windows\install.ps1 -Full -Standard
Keeps the Qwen3-Reranker-0.6B recall reranker instead of Instinct 2B INT8 (the stack before 2B became the default).

.EXAMPLE
powershell -ExecutionPolicy Bypass -File installers\windows\install.ps1
From a checkout: installs the CLI program only (without downloading models).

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
    [string]$ModelDir = (Join-Path $env:LOCALAPPDATA "AgentsMemoryLedger\models"),
    [switch]$Full,
    [switch]$HfMirror,
    [switch]$CpuOnly,
    [switch]$Standard,
    [switch]$NoAgents,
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

if ($Full) {
    $qwenRevision = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
    $hasCuda = $false
    if (-not $CpuOnly) {
        $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
        if ($smi) {
            try {
                $gpuList = & $smi.Source --query-gpu=name,memory.total --format=csv,noheader 2>$null
                if ($LASTEXITCODE -eq 0 -and ($gpuList | Where-Object { $_.Trim() }).Count -gt 0) {
                    $hasCuda = $true
                    Write-Output "Detected NVIDIA GPU: $($gpuList -join '; ')"
                }
            } catch { }
        }
    }
    if (-not $hasCuda) {
        Write-Output "No NVIDIA CUDA GPU detected (or -CpuOnly set): configuring BGE-M3 semantic recall on CPU."
    }
    # Instinct 2B needs native BF16 (compute capability 8.0+) and ~3.1 GiB VRAM on whichever GPU torch picks: every one has to.
    $instinct = $false
    if ($hasCuda -and -not $Standard) {
        try {
            $gpus = @(& $smi.Source --query-gpu=compute_cap,memory.total --format=csv,noheader,nounits 2>$null | Where-Object { $_.Trim() })
            $instinct = ($LASTEXITCODE -eq 0) -and $gpus.Count -gt 0 -and -not ($gpus | Where-Object {
                $cap, $mib = $_ -split ","; [double]$cap -lt 8.0 -or [int]$mib -lt 4000 })
        } catch { }
        if (-not $instinct) { Write-Output "This GPU lacks native BF16 or 4 GB of VRAM: using the Qwen3-Reranker-0.6B reranker." }
    }

    $modelVenv = Join-Path $InstallDir "model-venv"
    $modelPy = Join-Path $modelVenv "Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $modelPy)) {
        Write-Output "Creating model Python environment in $modelVenv..."
        $rest = @($python | Select-Object -Skip 1)
        & $python[0] @rest -m venv $modelVenv
        if ($LASTEXITCODE -ne 0) { throw "Failed to create model Python environment in $modelVenv." }
    }
    & $modelPy -m pip install --upgrade --disable-pip-version-check pip
    if ($LASTEXITCODE -ne 0) { throw "Failed to upgrade pip in $modelVenv." }
    if ($hasCuda) {
        # cu128: the build Instinct 2B was measured with (PyTorch 2.11); its wheels leave out pre-Ampere GPUs, which keep cu124
        $cuda = if ($instinct) { "cu128" } else { "cu124" }
        Write-Output "Installing PyTorch ($cuda) and model runtime packages..."
        & $modelPy -m pip install --upgrade --disable-pip-version-check torch --index-url "https://download.pytorch.org/whl/$cuda"
    } else {
        Write-Output "Installing PyTorch (CPU) and model runtime packages..."
        & $modelPy -m pip install --upgrade --disable-pip-version-check torch
    }
    if ($LASTEXITCODE -ne 0) { throw "Failed to install PyTorch in $modelVenv." }
    & $modelPy -m pip install --upgrade --disable-pip-version-check transformers safetensors sentence-transformers huggingface_hub
    if ($LASTEXITCODE -ne 0) { throw "Failed to install model dependencies in $modelVenv." }

    New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
    $bgeDir = Join-Path $ModelDir "bge-m3"
    $qwenDir = Join-Path $ModelDir "qwen3-base"
    $instinctDir = Join-Path $ModelDir "instinct-base"
    $instinctRevision = "37e8252adbae8b5c3cf41d8195a031f5d2da0398"
    $hfExe = Join-Path $modelVenv "Scripts\hf.exe"

    $prevHfEndpoint = $env:HF_ENDPOINT
    try {
        if ($HfMirror) {
            $env:HF_ENDPOINT = "https://hf-mirror.com"
            Write-Output "Using Hugging Face mirror: $($env:HF_ENDPOINT)"
        }
        if (-not (Test-Path -LiteralPath (Join-Path $bgeDir "config.json"))) {
            Write-Output "Downloading BAAI/bge-m3 into $bgeDir..."
            & $hfExe download BAAI/bge-m3 --local-dir $bgeDir
            if ($LASTEXITCODE -ne 0) { throw "Failed to download BAAI/bge-m3. Retry with -HfMirror if Hugging Face is unreachable." }
        } else {
            Write-Output "Reusing existing BGE-M3 directory: $bgeDir"
        }
        if ($hasCuda) {
            if (-not (Test-Path -LiteralPath (Join-Path $qwenDir "config.json"))) {
                Write-Output "Downloading pinned Qwen/Qwen3-Reranker-0.6B ($qwenRevision) into $qwenDir..."
                & $hfExe download Qwen/Qwen3-Reranker-0.6B --revision $qwenRevision --local-dir $qwenDir
                if ($LASTEXITCODE -ne 0) { throw "Failed to download Qwen/Qwen3-Reranker-0.6B. Retry with -HfMirror if Hugging Face is unreachable." }
            } else {
                Write-Output "Reusing existing Qwen3-Reranker-0.6B directory: $qwenDir"
            }
        }
        if ($instinct) {
            if (-not (Test-Path -LiteralPath (Join-Path $instinctDir "config.json"))) {
                Write-Output "Downloading pinned srpone/zoowork-instinct-reranker-2b ($instinctRevision) into $instinctDir..."
                & $hfExe download srpone/zoowork-instinct-reranker-2b --revision $instinctRevision --local-dir $instinctDir
                if ($LASTEXITCODE -ne 0) { throw "Failed to download srpone/zoowork-instinct-reranker-2b. Retry with -HfMirror if Hugging Face is unreachable, or use -Standard." }
            } else {
                Write-Output "Reusing existing Instinct 2B directory: $instinctDir"
            }
        }
    } finally {
        if ($null -eq $prevHfEndpoint) { Remove-Item Env:HF_ENDPOINT -ErrorAction SilentlyContinue }
        else { $env:HF_ENDPOINT = $prevHfEndpoint }
    }

    $setupArgs = @("setup", "--semantic-python", $modelPy, "--embedding-model", $bgeDir)
    if ($NoAgents) { $setupArgs += "--no-agents" }
    if ($hasCuda) {
        $srcRecall = Join-Path $Source "models\recall-lora\adapter.safetensors"
        $srcKeep = Join-Path $Source "models\keep-lora"
        if (-not (Test-Path -LiteralPath $srcRecall) -or -not (Test-Path -LiteralPath (Join-Path $srcKeep "adapter_model.safetensors"))) {
            throw "Bundled LoRA weights were not found under $Source\models. Run -Full from the agents-memory-ledger checkout."
        }
        $dstRecallDir = Join-Path $ModelDir "recall-lora"
        $dstKeepDir = Join-Path $ModelDir "keep-lora"
        New-Item -ItemType Directory -Force -Path $dstRecallDir, $dstKeepDir | Out-Null
        Copy-Item -LiteralPath $srcRecall -Destination (Join-Path $dstRecallDir "adapter.safetensors") -Force
        Copy-Item -Path (Join-Path $srcKeep "*") -Destination $dstKeepDir -Recurse -Force
        if ($instinct) {
            $srcInstinct = Join-Path $Source "models\instinct-2b\adapter-24l-e2.safetensors"
            if (-not (Test-Path -LiteralPath $srcInstinct)) { throw "Bundled Instinct 2B adapter was not found at $srcInstinct. Run -Full from the agents-memory-ledger checkout." }
            $dstInstinct = Join-Path $ModelDir "instinct-2b\adapter-24l-e2.safetensors"
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dstInstinct) | Out-Null
            Copy-Item -LiteralPath $srcInstinct -Destination $dstInstinct -Force
            # the 0.6B base stays: the reminder adapter rides it
            $setupArgs += @("--reranker-profile", "instinct-2b-int8", "--reranker-model", $instinctDir,
                "--reranker-adapter", $dstInstinct, "--reminder-model", $qwenDir)
        } else {
            $setupArgs += @("--reranker-model", $qwenDir, "--reranker-adapter", (Join-Path $dstRecallDir "adapter.safetensors"))
        }
        $setupArgs += @("--reminder-adapter", $dstKeepDir)
    }

    # shortcut: saving reminders stay off while false reminders are investigated (2026-12-17); an earlier install wrote
    # enabled = true into memory.toml, so the new default alone would not reach it. Drop this line once they are fixed.
    & $cli config --set models.reminder.enabled false | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Could not turn saving reminders off in memory.toml. Run 'agents-memory-ledger doctor' to inspect." }

    Write-Output "Running agents-memory-ledger setup and calibrating on your hardware..."
    $setupOut = (& $cli @setupArgs | Out-String)
    $setupExit = $LASTEXITCODE
    Write-Output $setupOut
    if ($setupExit -ne 0) {
        throw "agents-memory-ledger setup exited with code $setupExit. Run 'agents-memory-ledger doctor' to inspect."
    }

    # Start service briefly to verify live status fields before finishing
    & $cli service start | Out-Null
    # the sidecar answers once every model is loaded: Instinct 2B took up to ~104 s from cold
    $deadline = (Get-Date).AddSeconds(180)
    do {
        $sem = ((& $cli status | Out-String) | ConvertFrom-Json).semantic
        if ($sem.state -ne "starting") { break }
        Start-Sleep -Seconds 3
    } while ((Get-Date) -lt $deadline)
    $verified = ($sem.enabled -eq $true) -and ($sem.state -in @("ready", "indexing"))
    if ($hasCuda) {
        $verified = $verified -and ($sem.judge_loaded -eq $true)
    }
    if ($instinct) { $verified = $verified -and ($sem.judge_profile -eq "instinct-2b-int8") }
    if ($verified) {
        Write-Output "VERIFIED: semantic recall is active (device=$($sem.device), state=$($sem.state), judge_profile=$($sem.judge_profile), judge_loaded=$($sem.judge_loaded), reminder_loaded=$($sem.reminder_loaded))."
    } else {
        Write-Warning "Semantic stack is not fully loaded yet (state=$($sem.state), judge_profile=$($sem.judge_profile), judge_loaded=$($sem.judge_loaded), reminder_loaded=$($sem.reminder_loaded)). Run: agents-memory-ledger doctor"
    }
    Write-Output "Open a new terminal and run 'agents-memory-ledger doctor' to finish any client-specific hook steps."
    exit 0
}

if ($NoPath) { Write-Output "Command: $(Join-Path $bin 'agents-memory-ledger.cmd')" }
else { Write-Output "Open a new terminal so that 'agents-memory-ledger' is found, then:" }
Write-Output "  powershell -ExecutionPolicy Bypass -File installers\windows\install.ps1 -Full   recommended: full semantic stack (Instinct 2B INT8 on RTX 30+, ~3.1 GiB VRAM)"
Write-Output "  agents-memory-ledger setup                           lexical-only fallback (no model download)"
Write-Output "  agents-memory-ledger setup --from-hermes <profile>   bring an existing Hermes store and its settings"
Write-Output "  agents-memory-ledger doctor                          verify models, hooks and what is left to do"
