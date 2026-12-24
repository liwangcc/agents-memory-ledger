"""What connects an agent to the memory service: the MCP server (Codex and generic MCP agents), the Hermes memory
provider plugin, and their installation."""
import sys
from pathlib import Path


def hook_options(agent: str) -> tuple[str, Path]:
    """The --agent and --data-dir of a hook's command, as the installers write it. Not argparse: a host starts the
    command before every message, and argparse takes longer to load than the service to answer."""
    words = [part for word in sys.argv[1:] for part in (word.split("=", 1) if word.startswith("--") else [word])]
    given = dict(zip(words[::2], words[1::2], strict=True))
    if not set(given) <= {"--agent", "--data-dir"}:
        raise ValueError("an option no installer writes")
    if "--data-dir" not in given:
        from ..config import default_data_dir

        return given.get("--agent", agent), default_data_dir().expanduser().resolve()
    return given.get("--agent", agent), Path(given["--data-dir"]).expanduser().resolve()


def edits_fact(name: str, args: dict) -> bool:
    """Whether a host's tool call is a rewrite or deletion of an existing fact."""
    if name != "fact_store" or not isinstance(args, dict):
        return False
    action = args.get("action")
    return (action in ("change", "update", "correct", "forget", "remove", "forget_many")
            or (action == "add" and args.get("supersedes") is not None))


def whole(args: dict) -> dict:
    """Recover integer fields from protobuf doubles within their exact integer range."""
    def integer(value):
        if type(value) is float and value.is_integer():
            if abs(value) >= 2**53:
                raise ValueError("An integer is outside the exact range of the host's numeric format.")
            return int(value)
        return value

    out = dict(args)
    for key in ("fact_id", "limit"):
        if key in out:
            out[key] = integer(out[key])
    for key in ("fact_ids", "from"):
        if isinstance(out.get(key), list):
            out[key] = [integer(v) for v in out[key]]
    if isinstance(out.get("expect"), dict):
        out["expect"] = {key: integer(v) for key, v in out["expect"].items()}
    return out
