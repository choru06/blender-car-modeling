"""Offline, read-only lookup of one automotive topology case. No Blender needed."""

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "references" / "atlas"


def norm(s):
    return re.sub(r"[^a-z0-9가-힣]", "", unicodedata.normalize("NFKC", s).lower())


def find(query, cards):
    key = norm(query)
    scores = {}
    for c in cards:
        keys = [norm(x) for x in (c["id"], c["title"], *c["keywords"])]
        if key in keys:
            return c
        scores[c["id"]] = max((len(k) for k in keys if k and k in key and len(k) > 1), default=0)
    best = max(scores.values(), default=0)
    hits = [c for c in cards if best and scores[c["id"]] == best]
    return hits[0] if len(hits) == 1 else None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("query", nargs="*")
    p.add_argument("--list", action="store_true")
    p.add_argument("--json", action="store_true")
    p.add_argument("--brief", "--compact", action="store_true")
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cards = json.loads((ROOT / "index.json").read_text(encoding="utf8"))
    if a.list or not a.query:
        print(json.dumps({c["id"]: c["title"] for c in cards}, ensure_ascii=False))
        return 0
    card = find(" ".join(a.query), cards)
    if card is None:
        print(json.dumps({"status": "choose", "ids": [c["id"] for c in cards]}))
        return 2
    key = card["id"]
    files = {t: str(ROOT / (key + "." + t)) for t in ("md", "png", "obj")}
    if not all(Path(x).is_file() for x in files.values()):
        p.error("Incomplete atlas installation")
    if a.json:
        print(json.dumps(dict(card, **files), ensure_ascii=False))
    elif a.brief:
        print(card["title"], card["decision"], card["move"], card["verify"], files["png"], sep="\n")
    else:
        print(Path(files["md"]).read_text(encoding="utf8").split("## 원작")[0].rstrip())
        print(files["png"])
        print(files["md"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
