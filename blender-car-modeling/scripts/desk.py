"""The drawing board that stays switched on. draw and sketch read everything, solve everything and forget everything, every time. Here the photos, the draft and all sheets of the car stay in
memory, and one order moves one click, changes one turn: only that line is read again, only the sheets around it are solved again, only what changed is painted again. A second or so later the metal
stands beside the photo.

car.py desk open draw.json desk1            once, half a minute. The process stays, and goes by itself after two hours without an order
car.py desk desk1 "nudge Belt P1 2 0 -3"    an order, several with ; between them. Answers in numbers and with desk1/desk.jpg
car.py desk desk1 whole                     everything anew from the edited draw.json, exactly as draw and sketch do it
car.py desk desk1 close

The orders are listed in ORDERS and in references/desk.md. Every order is written into desk1/draw.json at once, so nothing hangs on the process"""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

IDLE = 2 * 3600.0  # s without an order after which the process goes
ORDERS = {
    "move": "LINE PHOTO CLICK X Y        a click goes to this pixel. CLICK: its number from 0, start or end. What others clicked on the same corner goes along",
    "nudge": "LINE PHOTO CLICK DX DY      the same by so many pixels",
    "add": "LINE PHOTO CLICK X Y        one more click behind this one",
    "del": "LINE PHOTO CLICK            one click less",
    "clicks": "LINE PHOTO [[x,y],..]       all clicks of a line in one photo",
    "turn": "LINE DEG [DEG ..]           how far the metal turns at a crease, from its start to its end. A ridge counts up, a hollow down",
    "say": "LINE {\"kind\": .., ..}       anything else draw knows of a line, or a new line. Needs whole",
    "drop": "LINE                        without this line. Needs whole",
    "look": "PHOTO [x0 y0 x1 y1]         what the picture shows from now on, in pixels of the photo. look auto: around whatever changed. look all: every photo, all of the car",
    "tell": "LINE                        clicks, turn, and how the metal took it",
    "undo": "                            the last order never happened",
    "whole": "                            everything anew, as draw and sketch do it",
    "close": "                            the process ends",
}


# ---------------------------------------------------------------------------------------------------------------- the short way in, without numpy
def ask(folder, text, wait=900.0):
    """Send orders to the desk of this folder -> its answer"""
    book = json.loads((folder / "desk.lock").read_text(encoding="utf8"))
    with socket.create_connection(("127.0.0.1", book["port"]), timeout=10) as s:
        s.settimeout(wait)
        s.sendall((json.dumps(dict(key=book["key"], text=text)) + "\n").encode("utf8"))
        got = b""
        while not got.endswith(b"\n"):
            more = s.recv(65536)
            if not more:
                raise ConnectionError("The desk stopped in the middle of an answer. See desk.log")
            got += more
    return json.loads(got)


def alive(folder):
    try:
        return ask(folder, "", 20.0).get("status") == "OK"
    except (OSError, ValueError, KeyError):
        return False


def main(args):
    if len(args) == 3 and args[0] == "open":
        src, folder = Path(args[1]).resolve(strict=True), Path(args[2]).resolve()
        if folder.exists():
            print(json.dumps(dict(status="ERROR", reason="open needs a fresh folder. An open desk takes its orders by its folder, a closed one is opened again with open FOLDER/draw.json and a new folder")))
            return 1
        folder.mkdir(parents=True)
        return start(src, folder)
    if len(args) >= 2 and args[0] not in ("open", "serve"):
        folder = Path(args[0]).resolve()
        if not (folder / "draw.json").is_file():
            print(json.dumps(dict(status="ERROR", reason=f"{args[0]} is no desk. car.py desk open draw.json FOLDER makes one")))
            return 1
        if not alive(folder):  # it was away too long, or the machine slept. The orders so far are all in draw.json
            if args[1:] == ["close"]:
                return 0
            if start(folder / "draw.json", folder, quiet=True):
                return 1
        out = ask(folder, " ".join(args[1:]))
        print(json.dumps(out, ensure_ascii=True, separators=(",", ":")))
        return 0 if out.get("status") == "OK" else 1
    if len(args) == 3 and args[0] == "serve":
        return serve(Path(args[1]), Path(args[2]))
    print(__doc__ + "\n\n" + "\n".join(f"{k:7}{v}" for k, v in ORDERS.items()))
    return 0 if args in ([], ["help"]) else 1


def start(src, folder, quiet=False):
    """Leave a process behind that has the car in memory"""
    (folder / "desk.lock").unlink(missing_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENCV_OPENCL_RUNTIME="disabled")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    apart = dict(creationflags=0x00000008 | 0x00000200) if os.name == "nt" else dict(start_new_session=True)  # detached, with no console of its own
    with (folder / "desk.log").open("a", encoding="utf8") as log:
        p = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "serve", str(src), str(folder)], stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=env, close_fds=True, **apart)
    begun = time.time()
    while time.time() - begun < 900:
        if (folder / "desk.lock").is_file():
            if not quiet:
                print(json.dumps(ask(folder, "look auto"), ensure_ascii=True, separators=(",", ":")))
            return 0
        if p.poll() is not None:
            said = (folder / "desk.log").read_text(encoding="utf8", errors="replace").strip().splitlines()
            print(json.dumps(dict(status="ERROR", reason=said[-1] if said else "The desk did not start")))
            return 1
        time.sleep(0.1)
    p.terminate()
    print(json.dumps(dict(status="ERROR", reason="The desk was not ready after a quarter of an hour. See desk.log")))
    return 1


def serve(src, folder):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from board import Board

    import secrets

    board = Board(src, folder)
    key = secrets.token_hex(16)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))  # nobody but this machine, and only who can read the folder
        s.listen(4)
        lock = folder / "desk.lock"
        new = folder / "desk.lock.new"
        new.write_text(json.dumps(dict(port=s.getsockname()[1], key=key, pid=os.getpid())), encoding="utf8")
        if os.name != "nt":
            new.chmod(0o600)
        new.replace(lock)
        try:
            while True:
                s.settimeout(IDLE if board.settled else 0.3)
                try:
                    c, _ = s.accept()
                except TimeoutError:
                    if board.settled:
                        return 0
                    board.settle()
                    continue
                with c:
                    c.settimeout(30)
                    try:
                        got = b""
                        while not got.endswith(b"\n") and len(got) < 4_000_000:
                            more = c.recv(65536)
                            if not more:
                                break
                            got += more
                        order = json.loads(got)
                        if not isinstance(order, dict) or not secrets.compare_digest(str(order.get("key")), key):
                            continue
                        text = str(order.get("text", "")).strip()
                        out = board.take(text) if text and text != "close" else dict(status="OK")
                        c.settimeout(30)
                        c.sendall((json.dumps(out, ensure_ascii=True) + "\n").encode("utf8"))
                        if text == "close":
                            return 0
                    except (OSError, ValueError):
                        continue
        finally:
            lock.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
