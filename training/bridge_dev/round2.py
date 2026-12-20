"""Synthetic full-store follow-up. Reuse the original runner without changing its frozen source."""
from pathlib import Path
from unittest.mock import patch

from context_write import enrich
from stories import build, STORIES
import run

ARMS = dict(A=(False, False, 5), B=(True, False, 5), T=(True, False, 5),
            C=(False, True, 5), D=(True, True, 5), V=(False, False, 10))


def main():
    write, measure = run.write_json, run.measure

    def record(path, data):
        if path.name == "plan.json":
            for file in ("round2.py", "stories.py", "context_write.py"):
                data["scripts"][file] = run.ch.file_sha(Path(__file__).with_name(file))
            data["diagnostics"] = ["native_only", "require_native", "prefix_3", "full"]
            data["arms_explained"] = dict(A="baseline", B="nickname", T="nickname + quoted subject",
                                          C="semantic", D="T + semantic", V="vector top 10")
        write(path, data)

    def trial(root, server, url, model, texts, queries, arm, params):
        writer = enrich if arm in ("T", "D") else run.metadata
        with patch.object(run, "metadata", writer):
            return measure(root, server, url, model, texts, queries, arm, params)

    with patch.multiple(run, SCENES=range(len(STORIES)), build=build, ARMS=ARMS,
                        write_json=record, measure=trial):
        run.main()


if __name__ == "__main__":
    main()
