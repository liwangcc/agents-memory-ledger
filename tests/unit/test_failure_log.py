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


def test_dependency_log_omits_body_and_traceback_message_but_keeps_site(tmp_path):
    import logging

    root = logging.getLogger()
    level, own = root.level, logging.getLogger("agents_memory_ledger").level
    handler = lifecycle.log_to_file(tmp_path)
    try:
        try:
            raise ValueError("synthetic-secret-body")
        except ValueError:
            logging.getLogger("third.party").exception("body=%s", "synthetic-secret-body")
    finally:
        root.removeHandler(handler)
        handler.close()
        root.setLevel(level)
        logging.getLogger("agents_memory_ledger").setLevel(own)
    lines = (tmp_path / lifecycle.LOG).read_text(encoding="utf-8")
    assert "ValueError" in lines and "test_failure_log.py:" in lines
    assert "synthetic-secret-body" not in lines
