"""DeepSeek Harness registration in a stand-in for its home: the plugin's copy, the cordis.patch.yml lines written out
to paste (dsh's own patch files are only read), the doctor and the command line."""
import json
import sys

import pytest

from agents_memory_ledger import doctor
from agents_memory_ledger.__main__ import main
from agents_memory_ledger.adapters import install


def test_dsh_install_status_repair_and_remove(tmp_path, capsys):
    home, data = tmp_path / "dsh", tmp_path / "it's data"
    target, lines = home / "agents-memory-ledger", data / install.DSH_PATCH
    assert install.dsh_status(data, home) == {"home": str(home), "plugin": "missing", "patch": "missing",
                                              "patch_file": None}
    done = install.install_dsh(data, home)
    assert done["plugin"] == "installed" and done["patch"] == "missing" and str(lines) in done["next"]
    assert sorted(path.name for path in target.iterdir()) == ["index.js", "package.json"]
    patch = lines.read_text(encoding="utf-8")
    assert f"name: '{(target / 'index.js').resolve().as_uri()}'" in patch and "dataDir: '" in patch
    assert f"command: '{sys.executable}'" in patch and "'it''s data'" not in patch  # quoted inside the full path
    assert str(data).replace("'", "''") in patch and "--agent', 'dsh'" in patch
    assert install.installed(data)["dsh"] == str(home) and not (home / "cordis.patch.yml").exists()

    profile = home / "profiles" / "web" / "cordis.patch.yml"
    profile.parent.mkdir(parents=True)
    profile.write_text("- insert:\n    - id: something-else\n      name: other\n" + patch, encoding="utf-8")
    assert install.dsh_status(data, home)["patch"] == "installed"
    assert install.dsh_status(data, home)["patch_file"] == str(profile)
    assert install.dsh_status(tmp_path / "other-data", home)["patch"] == "differs"  # mounted, for another directory
    once = {path.name: path.read_bytes() for path in target.iterdir()}
    assert install.install_dsh(data, home)["next"] == "restart dsh."
    assert {path.name: path.read_bytes() for path in target.iterdir()} == once

    (target / "index.js").unlink()
    profile.write_text("[]\n", encoding="utf-8")
    found = doctor.examine(data, tmp_path / "no-codex", tmp_path / "no-hermes", fix=True)
    assert "dsh" in found["repaired"] and install.dsh_status(data, home)["plugin"] == "installed"
    assert any(item["check"] == "dsh.patch" for item in found["findings"]), found

    profile.write_text(patch, encoding="utf-8")
    removed = install.remove_dsh(data, home)
    assert removed["plugin"] == "missing" and not target.exists() and not lines.exists()
    assert str(profile) in removed["next"] and "dsh" not in install.installed(data)
    target.mkdir(parents=True)
    (target / "package.json").write_text('{"name": "something-else"}', encoding="utf-8")
    with pytest.raises(RuntimeError):
        install.install_dsh(data, home)
    with pytest.raises(RuntimeError):
        install.remove_dsh(data, home)

    other = tmp_path / "dsh-cli"
    assert main(["agents", "install", "dsh", "--dsh-home", str(other), "--data-dir", str(data)]) == 0
    capsys.readouterr()
    assert main(["agents", "list", "--dsh-home", str(other), "--data-dir", str(data), "--codex-home",
                 str(tmp_path / "c"), "--hermes-home", str(tmp_path / "h")]) == 0
    assert json.loads(capsys.readouterr().out)["dsh"]["plugin"] == "installed"
