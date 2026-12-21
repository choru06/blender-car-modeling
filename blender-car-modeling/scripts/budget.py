"""Keep camera solving behind the first whole-vehicle draft. One vehicle per working folder."""

import json
import time
from pathlib import Path

NAME = ".car-budget.json"
SOLVES = 2
DRAFT_MINUTES = 20
DRAFTS = ("draft", "firstpass", "iterate")


def load(root):
    p = Path(root) / NAME
    try:
        data = json.loads(p.read_text(encoding="utf8"))
        assert isinstance(data["solves"], int) and isinstance(data["started"], (int, float))
        return data
    except (OSError, ValueError, KeyError, TypeError, AssertionError):
        # A missing or damaged log restarts the count. It never blocks work or grants approval.
        return dict(started=time.time(), solves=0, drafts=0, extra=[])


def save(root, data):
    (Path(root) / NAME).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")


def allow(root, action, reason=None):
    """Return a held result, or None when the solve may start."""
    data = load(root)
    if action != "photos" or data["solves"] < SOLVES:
        return None
    if reason:
        data["extra"].append(dict(at=time.time(), reason=reason))
        data["solves"] = SOLVES - 1
        save(root, data)
        return None
    first = not data["drafts"]
    return dict(
        status="REVIEW",
        stage="budget",
        issues=[
            dict(
                code="DRAFT_FIRST" if first else "SOLVE_LIMIT",
                where="cameras",
                severity="REVIEW",
                action="Draw the whole vehicle with firstpass or iterate and the best available poses."
                if first
                else "Correct the draft or its clicks with iterate, or run estimate and show the user.",
            )
        ],
        ready_for_panel_trial=False,
        brief=dict(
            next="iterate" if first else "iterate or estimate",
            failed_solves=data["solves"],
            override='--extra-solve "new evidence"',
        ),
    )


def note(root, action, info):
    """Malformed input is not a solve. A draft with real curves opens the next small budget."""
    data = load(root)
    if action == "photos" and info.get("stage") not in ("preflight", "budget"):
        data["solves"] = 0 if info.get("status") == "PASS" else data["solves"] + 1
    brief = info.get("brief") or {}
    if action in DRAFTS and (brief.get("curves") or brief.get("lines")):
        data["drafts"] += 1
        data["solves"] = 0
    save(root, data)
    minutes = int((time.time() - data["started"]) / 60)
    pace = dict(minutes=minutes, drafts=data["drafts"], failed_solves=data["solves"])
    if not data["drafts"] and minutes >= DRAFT_MINUTES:
        pace["warning"] = "DRAFT_OVERDUE"
    return pace
