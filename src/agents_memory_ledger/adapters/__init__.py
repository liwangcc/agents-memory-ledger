"""What connects an agent to the memory service: the MCP server (Codex and generic MCP agents), the Hermes memory
provider plugin, and their installation."""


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
