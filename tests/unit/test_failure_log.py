"""What the log says of a failure: its type and where it happened, never its message (which may quote a fact)."""
from agents_memory_ledger import lifecycle


def test_a_failure_is_logged_by_type_and_place_without_its_message():
    def inner():
        raise KeyError("The red umbrella is beside the garden gate.")

    def outer():
        inner()

    try:
        outer()
    except KeyError as exc:
        said = lifecycle.failed(exc)
    assert said.startswith("KeyError at test_failure_log.py:")
    assert said.index(" inner") < said.index(" outer")  # innermost first
    assert "umbrella" not in said
    assert lifecycle.failed(ValueError("never raised")) == "ValueError"  # no traceback, no place
