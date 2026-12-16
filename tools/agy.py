"""Run Antigravity's headless agent CLI (agentapi) against the running Antigravity app (user 2026-11-23: relabel with Gemini Flash).

Finds the live language server from ~/.gemini/antigravity/daemon/hub_<port>.json (pid still running), sets ANTIGRAVITY_LS_ADDRESS and
ANTIGRAVITY_CSRF_TOKEN for the child only (the token is never printed), and passes the arguments through:
    py -3.12 tools/agy.py new-conversation --model=flash --title=<t> "<prompt>"
    py -3.12 tools/agy.py get-conversation-metadata <id>
    py -3.12 tools/agy.py send-message <id> "<text>"
    py -3.12 tools/agy.py steps <id>      # status of each step (local conversation db, read only)
    py -3.12 tools/agy.py reply <id> [A]  # text between <<<A and A>>> in the agent's messages (default A), else nothing
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HOME = Path(os.path.expanduser("~/.gemini/antigravity"))
EXE = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/antigravity/resources/bin/language_server.exe"


def alive(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def hub() -> dict:
    for f in sorted((HOME / "daemon").glob("hub_*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        d = json.loads(f.read_text(encoding="utf-8"))
        if alive(int(d["pid"])):
            return d
    raise SystemExit("Antigravity is not running (no live hub_*.json): open the Antigravity app first")


def db_steps(cid: str) -> list[tuple[int, int, int, bytes]]:
    import sqlite3
    p = HOME / "conversations" / f"{cid}.db"
    if not p.exists():
        return []
    c = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        return [(int(i), int(t), int(s), b or b"") for i, t, s, b in c.execute("select idx, step_type, status, step_payload from steps order by idx")]
    finally:
        c.close()


def reply(cid: str, mark: str = "A") -> str | None:
    """Last text between <<<mark and mark>>> written by the agent (step type 15 = model response; the prompt itself is skipped)."""
    import re
    # only a JSON object counts: the agent also quotes the markers while thinking ("answer between <<<J and J>>>")
    pat = re.compile(rb"<<<" + re.escape(mark.encode()) + rb"\s*(\{.*?\})\s*" + re.escape(mark.encode()) + rb">>>", re.S)
    found = None
    for _, typ, _, payload in db_steps(cid):
        if typ == 15:
            for m in pat.finditer(payload):
                found = m.group(1)
    return None if found is None else found.decode("utf-8", "replace")


def main(args: list[str]) -> int:
    if args and args[0] == "steps":
        for i, t, s, _ in db_steps(args[1]):
            print(i, t, s)
        return 0
    if args and args[0] == "reply":
        r = reply(args[1], *(args[2:3] or []))
        if r is not None:
            sys.stdout.buffer.write(r.encode("utf-8"))
        return 0 if r is not None else 1
    d = hub()
    env = dict(os.environ, ANTIGRAVITY_LS_ADDRESS=f"127.0.0.1:{d['httpPort']}", ANTIGRAVITY_CSRF_TOKEN=d["csrfToken"])
    return subprocess.run([str(EXE), "agentapi", *args], env=env).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
