"""Launch the bundled HTTP/1.1 sidecar with the Python that has torch."""
import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("engine") / "semantic" / "managed_server.py"), run_name="__main__")
