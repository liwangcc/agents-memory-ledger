"""The token file is this account's alone, whatever its directory hands down to the files in it."""
import os
import re
import stat
import subprocess

import pytest

from agents_memory_ledger import lifecycle

EVERYONE = "*S-1-1-0"


def sddl(path, tmp_path) -> str:
    """The file's security descriptor in SDDL: account names in it are SIDs or fixed two-letter codes."""
    out = tmp_path / "acl.txt"
    subprocess.run(["icacls", str(path), "/save", str(out)], check=True, capture_output=True)
    return out.read_text(encoding="utf-16-le").splitlines()[1]


@pytest.mark.skipif(os.name != "nt", reason="Windows permissions")
def test_windows_token_file_does_not_inherit(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    # a directory like the profile's, granting another principal everything written into it
    subprocess.run(["icacls", str(data), "/grant", f"{EVERYONE}:(OI)(CI)M"], check=True, capture_output=True)
    (data / "ordinary.txt").write_text("x", encoding="ascii")
    assert ";WD)" in sddl(data / "ordinary.txt", tmp_path)  # Everyone reaches an ordinary file here

    for _ in range(2):  # a first start, and a restart over the old file
        token = lifecycle.publish(data, data / "service.token", "127.0.0.1", 1)
        assert (data / "service.token").read_text(encoding="ascii") == token
        descriptor = sddl(data / "service.token", tmp_path)
        dacl = descriptor[descriptor.index("D:"):]
        assert dacl.startswith("D:P"), dacl  # protected: nothing is inherited later either
        entries = re.findall(r"\(([^)]*)\)", dacl)
        sid = lifecycle.user_sid()
        # Windows SDDL abbreviates the built-in local Administrator (RID 500, e.g. runneradmin on CI) to "LA".
        allowed_user = {"LA", sid} if re.fullmatch(r"S-1-5-21-\d+-\d+-\d+-500", sid) else {sid}
        principals = sorted(e.rsplit(";", 1)[1] for e in entries)
        assert any(principals == sorted([user, "SY", "BA"]) for user in allowed_user), dacl
        assert all(e.split(";")[:3] == ["A", "", "FA"] for e in entries), dacl  # allow, not inherited, full


@pytest.mark.skipif(os.name != "nt", reason="Windows permissions")
def test_no_token_file_when_it_cannot_be_restricted(tmp_path, monkeypatch):
    def fails(name, *args):
        raise subprocess.CalledProcessError(5, name)

    monkeypatch.setattr(lifecycle, "_windows_tool", fails)
    with pytest.raises(RuntimeError, match="could not be restricted"):
        lifecycle.publish(tmp_path, tmp_path / "service.token", "127.0.0.1", 1)
    assert not (tmp_path / "service.token").exists() and not (tmp_path / lifecycle.ADDRESS).exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_posix_token_file_is_owner_only(tmp_path):
    lifecycle.publish(tmp_path, tmp_path / "service.token", "127.0.0.1", 1)
    assert stat.S_IMODE((tmp_path / "service.token").stat().st_mode) == 0o600
