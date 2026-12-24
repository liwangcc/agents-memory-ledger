"""What the settings page asks of a running service beyond the agents' API: the doctor and its repairs, the
agents' registrations, a backup of the store, the last lines of the log, the migration report, and a change of
memory.toml. All of it behind the same token."""
from __future__ import annotations

import json

from . import backup, doctor, lifecycle, migrate
from . import config as settings
from .adapters import install


def routes(service, refusal) -> list:
    data_dir = service.config.data_dir

    def homes() -> tuple:
        registered = install.installed(data_dir)
        return install.codex_home(), install.hermes_home(registered.get("hermes"))

    def agents(_request: dict) -> dict:
        codex, hermes = homes()
        return {"codex": install.guarded(install.codex_status, data_dir, codex) if codex.is_dir() else None,
                "hermes": install.guarded(install.hermes_status, data_dir, hermes) if hermes.is_dir() else None}

    def repair(request: dict) -> dict:
        agent = request["data"].get("agent")
        if agent not in ("codex", "hermes"):
            raise refusal("invalid", 'agent is "codex" or "hermes".')
        home = homes()[agent == "hermes"]
        if not home.is_dir():
            raise refusal("invalid", f"{agent} was not found on this machine.")
        done = install.guarded(getattr(install, f"install_{agent}"), data_dir, home)
        if "error" in done:
            raise refusal("invalid", done["error"])
        return done

    def logs(_request: dict) -> dict:
        path = data_dir / lifecycle.LOG
        return {"lines": path.read_text(encoding="utf-8", errors="replace").splitlines()[-200:] if path.is_file() else []}

    def copy(_request: dict) -> dict:
        database = service.config.file(service.config.values["storage"]["database"])
        return backup.backup(database, data_dir / "backups")

    def migration(_request: dict) -> dict:
        report = data_dir / migrate.REPORT
        return json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}

    def current(_request: dict) -> dict:
        """What memory.toml says now, beside what this service started with: a saved change waits for a restart."""
        on_disk, after_restart = settings.load(data_dir, {}), settings.load(data_dir)
        return {"file": on_disk.values, "running": service.config.values, "warnings": on_disk.warnings,
                "restart_required": after_restart.values != service.config.values}

    def change(request: dict) -> dict:
        updates = request["data"].get("updates")
        if not isinstance(updates, dict) or not updates:
            raise refusal("invalid", 'updates is an object such as {"lifecycle.idle_seconds": 120}.')
        try:
            return {"written": settings.write(data_dir, updates), "restart_required": True}
        except settings.ConfigError:
            raise refusal("invalid", "The setting name or value is invalid. Check the local configuration.") from None

    def standing(request: dict) -> dict:
        """The user's own text in place of the standing memory."""
        text = request["data"].get("text")
        if not isinstance(text, str):
            raise refusal("invalid", "text is the standing memory, one entry a line.")
        try:
            return service.memory.standing(text)
        except ValueError as exc:
            raise refusal("invalid", str(exc)) from None

    return [("GET", r"/v1/standing", lambda _request: service.memory.standing()), ("POST", r"/v1/standing", standing),
            ("GET", r"/v1/doctor", lambda _request: doctor.examine(data_dir, *homes())),
            ("POST", r"/v1/doctor/fix", lambda _request: doctor.examine(data_dir, *homes(), fix=True)),
            ("GET", r"/v1/agents", agents), ("POST", r"/v1/agents/repair", repair), ("GET", r"/v1/logs", logs),
            ("POST", r"/v1/backup", copy), ("GET", r"/v1/migration", migration), ("GET", r"/v1/config", current),
            ("POST", r"/v1/config", change)]
