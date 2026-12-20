"""Windows-only diagnostic. Recheck existing WSL outputs without the optional stemmer."""
from pathlib import Path
import sys

if sys.platform != "win32":
    raise SystemExit("run with the repository Windows venv")
sys.modules["snowballstemmer"] = None
from audit import check
from challenge import DEST, load, require

result = check(Path(sys.argv[1]))
require(result == load(DEST / "audit-wsl.json"), "another environment difference remains")
print("STEMMING CHECK OK", result["suites"]["locomo"]["gate"])
