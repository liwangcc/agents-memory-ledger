"""What connects an agent to the memory service: the MCP server (Codex and generic MCP agents), the Hermes memory
provider plugin, and their installation."""


def edits_fact(name: str, args: dict) -> bool:
    """Whether a host's tool call is a rewrite or deletion of an existing fact, or of its document."""
    if name != "fact_store" or not isinstance(args, dict):
        return False
    action = args.get("action")
    return (action in ("change", "update", "correct", "forget", "remove", "forget_many", "document")
            or (action == "add" and args.get("supersedes") is not None))
