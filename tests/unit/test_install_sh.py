"""install.sh, as far as it goes without a download: what it says it would install on a machine, and that it changes nothing."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.name != "posix", reason="for Linux and macOS")
SCRIPT = Path(__file__).resolve().parents[2] / "install.sh"


@pytest.fixture
def check(tmp_path):
    """install.sh --check on a machine with these GPUs, system and commands."""
    home, bin_ = tmp_path / "home", tmp_path / "bin"
    home.mkdir(), bin_.mkdir()

    def put(name, text):
        (bin_ / name).write_text(f"#!/bin/sh\n{text}\n", encoding="utf-8")
        (bin_ / name).chmod(0o755)

    def run(*options, gpus="", system="Linux", machine="x86_64", python=True, piped=False, free=50):
        put("df", f"echo Filesystem; echo disk 0 0 {free * 1048576} 0% /")
        put("nvidia-smi", f"printf '{gpus}'" if gpus else "exit 9")
        put("uname", f'[ "$1" = -m ] && echo {machine} || echo {system}')
        put("python3.12", f'exec "{sys.executable}" "$@"' if python else "exit 1")
        for name in () if python else ("python3.13", "python3.11", "python3.14", "python3", "python"):
            put(name, "exit 1")
        command = ["bash", "-s", "--", *options] if piped else ["bash", str(SCRIPT), *options]
        env = {"PATH": f"{bin_}:/usr/bin:/bin", "HOME": str(home), "LANG": "C.UTF-8"}
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30,
                              **({"stdin": SCRIPT.open()} if piped else {"stdin": subprocess.DEVNULL}))
        assert not list(home.iterdir())
        return done.returncode, done.stdout + done.stderr
    return run


@pytest.mark.parametrize("gpus,options,recall", [
    ("8.6, 10240, NVIDIA GeForce RTX 3080\\n", (), "Instinct 2B"),
    ("8.9, 8188, NVIDIA GeForce RTX 4060 Laptop GPU\\n", ("--cpu-only",), "without a reranker"),
    ("7.5, 8192, NVIDIA GeForce RTX 2070\\n", (), "without a reranker"),
    ("8.6, 2048, NVIDIA RTX A400\\n", (), "without a reranker"),
    ("8.9, 24564, A\\n6.1, 6144, B\\n", (), "without a reranker"),  # torch may pick either
    ("", (), "without a reranker"), ("", ("--cli-only",), "by words only")])
def test_what_runs_on_a_machine(check, gpus, options, recall):
    for piped in (False, True):
        code, said = check("--check", *options, gpus=gpus, piped=piped)
        assert code == 0 and recall in said and "Nothing was changed" in said, said


def test_a_mac(check):
    assert "without a reranker" in check("--check", system="Darwin", machine="arm64")[1]
    code, said = check("--check", system="Darwin", machine="x86_64")
    assert code == 0 and "by words only" in said and "Intel Macs" in said
    code, said = check("--check", system="Darwin", machine="arm64", python=False)
    assert code == 3 and "brew install" in said and "astral.sh/uv" in said


def test_nothing_goes_into_or_out_of_a_directory_of_the_users(check, tmp_path):
    own = tmp_path / "ai"
    (own / "models").mkdir(parents=True)
    code, said = check("--check", "--dir", str(own))
    assert code == 2 and "holds other files" in said
    code, said = check("--uninstall", "--dir", str(own))
    assert code == 1 and "installed nothing" in said and (own / "models").is_dir()
    (own / ".agents-memory-ledger-app").touch()  # ours, with something of theirs in it
    (own / "models/bge-m3").mkdir()
    (own / "models/theirs").mkdir()
    code, said = check("--check", "--uninstall", "--dir", str(own))
    assert code == 0 and "Nothing was changed" in said and (own / "models/bge-m3").is_dir()
    code, said = check("--uninstall", "--dir", str(own))
    assert "keep their entries" in said  # there is no program to ask
    assert code == 0 and "holds other files" in said and [p.name for p in (own / "models").iterdir()] == ["theirs"]


def test_what_stops_it(check):
    code, said = check("--check", gpus="8.6, 10240, NVIDIA GeForce RTX 3080\\n", free=9)
    assert code == 3 and "Not enough room" in said
    code, said = check(python=False)  # not only looking: nothing is begun either
    assert code == 3 and "Python 3.11 or newer" in said and "none that can be used" in said
    assert check("--bogus")[0] == 2 and check("--dir", "here")[0] == 2 and check("--source", "/nowhere/at-all")[0] == 2
    code, said = check(system="MINGW64_NT-10.0")
    assert code == 3 and "install.ps1" in said
