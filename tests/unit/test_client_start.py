"""Exercise Windows process selection on every platform without launching an external process."""
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from agents_memory_ledger import client


@pytest.fixture
def win(monkeypatch):
    monkeypatch.setattr(client, "os", SimpleNamespace(name="nt", environ={}))
    for mask, name in enumerate(("DETACHED_PROCESS", "CREATE_NEW_PROCESS_GROUP", "CREATE_NO_WINDOW",
                                 "CREATE_BREAKAWAY_FROM_JOB")):
        monkeypatch.setattr(subprocess, name, 1 << mask, raising=False)
    spawn, run, held = Mock(), Mock(), Mock()
    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(client, "_in_a_job", held)
    return spawn, run, held


def test_windows_direct_launch_when_the_child_is_free(win):
    spawn, run, held = win
    held.return_value = False
    assert client._start(["python", "service"], {}) is spawn.return_value
    assert spawn.call_args.kwargs["creationflags"] == 15
    run.assert_not_called()
    spawn.return_value.kill.assert_not_called()


@pytest.mark.parametrize("started", [True, False])
def test_windows_wmi_receives_arguments_and_environment_without_interpolation(win, started):
    spawn, run, held = win
    held.return_value = True
    if not started:
        spawn.side_effect = OSError("job locked")
    command = ["python", "service", "--data-dir", "path with space & quote'"]
    environ = {"TEMP": "local-temp"}
    assert client._start(command, environ) is None
    if started:
        assert spawn.return_value.method_calls == [call.kill(), call.wait()]
    args, kwargs = run.call_args
    assert args[0][-1] == client._VIA_WMI and command[-1] not in args[0][-1]
    assert kwargs["check"] and kwargs["timeout"] == 60 and kwargs["creationflags"] == 4
    assert kwargs["env"] == {"TEMP": "local-temp", "AGENTS_MEMORY_LEDGER_START": subprocess.list2cmdline(command)}
    assert environ == {"TEMP": "local-temp"}


def test_windows_wmi_failure_falls_back_to_an_ordinary_child(win):
    spawn, run, _ = win
    fallback = Mock()
    spawn.side_effect = [OSError("job locked"), fallback]
    run.side_effect = subprocess.CalledProcessError(1, "powershell")
    assert client._start(["python", "service"], {}) is fallback
    assert [c.kwargs["creationflags"] for c in spawn.call_args_list] == [15, 7]
