"""What the desk holds in memory: photos, draft, lines, sheets, and how one change runs through them. See desk.py"""

from fnmatch import fnmatchcase
import json
import os
from pathlib import Path
import shlex
import time
import traceback

import cv2
import numpy as np

import draw
import edit
import fit
import kept
import live
import sheets
import sketch
import turn_profile
from quality import check, read

FINE = 4  # places along the side of a square of the scaffold. sketch takes one more
STILL = 0.05  # mm. What moves by less has not moved
WIDE = 620  # px of one picture in a row


def at_share(X, u):
    s = edit.measure(X)
    return np.stack([np.interp(np.asarray(u) * s[-1], s, c) for c in X.T], -1)


def moved(X, was, now):
    """X, points along a line, taken along as that line goes from was to now"""
    s = edit.measure(was)
    u = np.array([np.interp(edit.near(was, p)[2], np.arange(len(was)), s) for p in X]) / max(s[-1], 1e-9)
    return X + at_share(now, u) - at_share(was, u)


class Board:
    def __init__(self, src, folder):
        self.folder, self.past, self.views = Path(folder), [], None
        kept.on()
        spec = read(src)
        away = lambda f: self.road((Path(src).parent / f).resolve())
        for k in ("plan", "cameras", "body"):
            if isinstance(spec.get(k), str):
                spec[k] = away(spec[k])
        if isinstance(spec.get("images"), str):
            spec["images"] = away(spec["images"])
        elif isinstance(spec.get("images"), dict):
            spec["images"] = {k: away(f) for k, f in spec["images"].items()}
        self.spec = spec
        self.whole()

    def road(self, f):
        try:
            return os.path.relpath(f, self.folder.resolve()).replace(os.sep, "/")
        except ValueError:  # another drive
            return str(f)

    def save(self):
        new = self.folder / "draw.json.new"
        new.write_text(json.dumps(self.spec, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
        new.replace(self.folder / "draw.json")

    # ------------------------------------------------------------------------------------------------------------ everything, once
    def whole(self):
        """The long way: draw and sketch as they are"""
        self.save()
        home, k = next(p for p in (self.folder / f"plan{i}" for i in range(1, 10**6)) if not p.exists()), {}
        self.home = home
        rep = draw.run(self.folder / "draw.json", home, keep=k)
        self.issues = [f"{i['code']} {i['where']}" for i in rep["issues"]]
        self.know, self.lines = k, k["spec"]["lines"]  # those said beside another one have clicks of their own here
        m, S, state = sketch.sheets_of(home / "live.json")
        self.m, self.S, self.C, self.plan = m, S, {n: np.asarray(X, float) for n, X in state["C"].items()}, state["spec"]
        self.raw, self.drawn_ = dict(k["raw"]), dict(k["C"])
        self.nodes = {n: np.asarray(p, float) for n, p in k["plan"]["nodes"].items()}
        self.quads, self.belongs = np.asarray(m["quads"]), S.belongs
        self.bind()
        self.lay_out()
        self.changed, self.now, self.settled, self.open_mm = {}, {}, True, 0.0

    def bind(self):
        """Which point of the scaffold lies where on which line, and how the points between the lines go along"""
        P = np.asarray(self.S.P0, float)
        pairs, side = live.bind(dict(points=P, on_line=self.m["on_line"]), self.C)
        rows = {}
        for v, n, u in pairs:
            rows.setdefault(n, []).append((v, u, side[v]))
        self.on = {n: (np.array([r[0] for r in x]), np.array([r[1] for r in x]), np.array([r[2] for r in x])) for n, x in rows.items()}
        self.twin = sketch.twins(P)
        self.between = sketch.Between(P, self.quads, {v for v, _, _ in pairs} | {int(v) for v in self.S.d} | {int(self.twin[v]) for v in self.S.d})

    def lay_out(self):
        """The fine skin: where on its square of the scaffold every place lies, and its triangles"""
        u = np.linspace(0, 1, FINE)
        a, b = (x.ravel() for x in np.meshgrid(u, u, indexing="ij"))
        self.share = np.stack([(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b], 1)
        Q, k = self.quads, FINE * FINE
        self.outward = sheets.outward(self.S.P0, Q, self.belongs)
        i, j = (x.ravel() for x in np.meshgrid(np.arange(FINE - 1), np.arange(FINE - 1), indexing="ij"))
        c = np.stack([i * FINE + j, (i + 1) * FINE + j, (i + 1) * FINE + j + 1, i * FINE + j + 1], 1)
        self.tri = (np.concatenate([c[:, [0, 1, 2]], c[:, [0, 2, 3]]])[None] + (np.arange(len(Q)) * k)[:, None, None]).reshape(-1, 3)
        look = self.plan.get("look") or []
        of = [next((c_ for k_, c_ in look if fnmatchcase(o, k_)), "paint") for o in (str(o).split("~")[0].split(".")[0] for o in self.m["owner"])]
        self.names = sorted(set(of))
        self.mat = np.repeat([self.names.index(x) for x in of], 2 * (FINE - 1) ** 2)
        self.X, self.N = np.zeros((len(Q) * k, 3)), np.zeros((len(Q) * k, 3))
        self.paint(np.arange(len(Q)))

    def paint(self, faces):
        """Lay these squares on their sheets"""
        k = FINE * FINE
        i = (faces[:, None] * k + np.arange(k)).ravel()
        P = sketch.settled(self.S.P0, self.S, self.between, self.twin)
        X = np.einsum("kc,fcx->fkx", self.share, P[self.quads[faces]]).reshape(-1, 3)
        X, N = self.S.onto(X, np.repeat(faces, k))
        N = N * np.sign((N * np.repeat(self.outward[faces], k, 0)).sum(1) + 1e-12)[:, None]
        self.X, self.N = self.X.copy(), self.N.copy()
        self.X[i], self.N[i] = np.nan_to_num(X), N

    # ------------------------------------------------------------------------------------------------------------ one change
    def read_again(self, names):
        """These lines from their clicks -> the lines that come out elsewhere: {name: (as it was read before, as it is read now)}"""
        k = self.know
        cams, sizes, grey = k["cams"], k["sizes"], k["grey"]
        names = list(names)
        for n, r in self.spec["lines"].items():
            if r.get("beside") in names and n not in names:
                names.append(n)
        for n in names:
            r = self.spec["lines"][n]
            if "beside" in r:
                k["shown"].pop(r["beside"], None)
                r = draw.seen_beside(n, r, self.spec["lines"], k["shown"], cams, sizes, grey, k["T"], k["old"])
            self.lines[n] = r
            k["seen"][n] = draw.reads_of(n, r, self.spec.get("snap_px"), grey, sizes)
        ends = draw.ends_of(self.lines, cams)
        tips = draw.tips_of(self.lines, ends, sizes)
        own = lambda r: () if r.get("kind") == "part" or "beside" in r else k["spine"]
        for n in names:
            k["first"][n] = draw.read_first(k["seen"][n], cams, sizes, k["T"], k["old"].get(n), tips[n], own(self.lines[n]), draw.softness(self.lines[n]))
        pins = draw.corners_first(ends, tips, k["seen"], k["first"], cams, sizes, lines=self.lines)
        names += [n for n in pins if n not in names and not draw.same_places(pins[n], k["pins"][n])]  # a corner that moved takes along what else was clicked on it
        k["ends"], k["tips"], k["pins"] = ends, tips, pins
        out = {}
        for n in names:
            X, sure, _, lead = draw.drawn(self.lines[n], k["seen"][n], cams, sizes, k["T"], k["old"].get(n), tips[n], pins[n], own(self.lines[n]))
            out[n] = self.raw[n], X
            self.raw = {**self.raw, n: X}
            if n in k["told"]:
                k["told"] = {**k["told"], n: (sure, lead)}
        return out

    def carry(self, new):
        """The lines in their places on the car after that. What ends on them comes along as draw would have it -> how far each went, and how all of them lay before"""
        k = self.know
        single = {**k["single"], **{n: now for n, (_, now) in new.items() if n in k["single"]}}
        C = {n: X.copy() for n, X in single.items()}
        draw.led_together(C, k["old"], k["told"], self.spec.get("drop", ()), k["ends"], k["tips"], k["seen"], k["cams"], k["sizes"], k["T"], k["folds"], self.lines)
        glued, went = k["glued"], {}
        k["single"], k["glued"] = single, C
        for n, X in C.items():
            if n in glued and n in self.C and (len(X) != len(glued[n]) or np.abs(X - glued[n]).max() > 1e-9):
                u = np.linspace(0, 1, 60)
                far = float(np.linalg.norm(at_share(X, u) - at_share(glued[n], u), axis=1).max())
                if far > STILL:
                    went[n] = far
        was, mine = self.C, dict(self.C)
        for n in went:
            mine[n] = moved(mine[n], glued[n], C[n])
            if n in self.drawn_:
                self.drawn_ = {**self.drawn_, n: moved(self.drawn_[n], glued[n], C[n])}
        self.C, nodes = mine, dict(self.nodes)
        for q, p in self.nodes.items():
            shift = [at_share(mine[n], np.array([u]))[0] - x for n in went for x, gap, i in [edit.near(was[n], p)] if gap < 2.0 for u in [edit.share(was[n], i)]]
            if shift:
                nodes[q] = p + max(shift, key=np.linalg.norm)
        self.nodes = nodes
        return went, was

    def set_down(self, went, was):
        """The scaffold under the moved lines, and what the sheets were told of them -> sheets that have something new to hear"""
        S, P = self.S, self.S.P0
        D, many = np.zeros_like(P), np.zeros(len(P))
        for n in went:
            if n in self.on:
                v, u, side = self.on[n]
                shift = at_share(self.C[n], u) - at_share(was[n], u)
                shift[:, 1] *= side
                np.add.at(D, v, shift), np.add.at(many, v, 1)
        D /= np.maximum(many, 1)[:, None]
        D[np.abs(P[:, 1]) < 1e-6, 1] = 0
        S.P0 = P + self.between(D)
        S.more = {g: [(a, b, t, X + (1 - t) * D[a] + t * D[b], *r) for a, b, t, X, *r in rows] for g, rows in S.more.items()}
        hot = np.linalg.norm(D, axis=1) > STILL
        return {g for v in np.flatnonzero(hot) for g in S.of.get(int(v), ())}, hot

    def rest_again(self, touched):
        """Where these sheets stand when nothing pulls goes along with the lines as well"""
        S, k = self.S, self.know
        if not k["skin"]:
            return
        panels = {p: s for p, s in k["plan"]["panels"].items() if S.root.get(p) in touched}
        one = [g for g in k["one"] if all(p in panels for p in g)]
        metal = draw.rest(k["skin"], panels, self.nodes, self.drawn_, k["T"], one)
        rest, k0 = dict(S.rest), 0
        c = S.c.copy()
        for g, f in S.made.items():
            if g in touched and S.rest.get(g) is not None:
                new = S.at_rest(g, sheets.metal_of(metal, [p for p, r in S.root.items() if r == g]))
                if new is not None:
                    c[k0 : k0 + f.n0] += new - rest[g]
                    rest[g] = new
            k0 += f.n0
        S.rest, S.c = rest, c

    def solve(self, touched):
        S = self.S
        S.fit(only=set(touched), done=0.6, most=4, enough=0.002)  # what lies farther off hears of it while nobody waits, see settle
        self.open_mm = S.steps[-1] if S.steps else 0.0
        self.settled = False
        return touched

    def settle(self):
        """While nobody asks for anything all sheets go on coming to terms, a few steps at a time -> whether they have"""
        if not self.settled:
            self.S.fit(done=0.3, most=3)
            self.open_mm = self.S.steps[-1]
            if self.open_mm <= 0.3:
                self.settled = True
                self.paint(np.arange(len(self.quads)))
        return self.settled

    def change(self, names, turns=()):
        """Everything one order sets going"""
        clock = [time.perf_counter()]
        tick = lambda: clock.append(time.perf_counter())
        went, hot, touched = {}, np.zeros(len(self.S.P0), bool), set()
        if names:
            new = self.read_again(names)
            tick()
            went, was = self.carry(new)
            tick()
            touched, hot = self.set_down(went, was)
            self.rest_again(touched)
            tick()
        for n in turns:
            touched |= self.turn(n)
        if touched:
            free = self.solve(touched)
            tick()
            self.paint(np.flatnonzero(np.isin(self.belongs.astype(str), sorted(map(str, free))) | hot[self.quads].any(1)))
            tick()
        self.pace = np.diff(clock).round(3).tolist()
        self.changed = {n: round(x, 1) for n, x in sorted(went.items(), key=lambda r: -r[1])}
        return set(names) | set(turns)

    def turn(self, n):
        """A crease that turns by other degrees now -> its sheets"""
        S, r = self.S, self.spec["lines"][n]
        seq = [int(v) for v in S.on.get(n, ())]
        mine = [v for v in seq if v in S.bend]
        check(mine, f"{n}: no crease between two sheets until now. Say it with say and run whole")
        rule = {k: r[k] for k in ("radius_mm", "turn_deg", "fade_mm") if k in r}
        deg = turn_profile.degrees(rule, n)
        s = sheets.fold_distances(S.P0, seq)
        goal = np.interp(s / max(s[-1], 1e-9), np.linspace(0, 1, len(deg)), deg) if len(deg) > 1 else deg[0] * sheets.fold_fade(s, rule.get("fade_mm", 0))
        if np.min(goal) * np.max(goal) >= 0 and "turn_kind" not in r:  # whether it is a ridge or a hollow the metal around it has said, as in sheets.right_way
            goal = np.abs(goal) * (np.sign(np.median([S.bend[v][5] for v in mine])) or 1.0)
        S.bend = {**S.bend, **{v: (*S.bend[v][:5], float(goal[i])) for i, v in enumerate(seq) if v in S.bend}}
        return {g for v in mine for g in S.of[v]}

    # ------------------------------------------------------------------------------------------------------------ orders
    KEPT = ("C", "raw", "drawn_", "nodes", "X", "N", "changed", "settled", "open_mm")

    def remember(self):
        S, k = self.S, self.know
        self.past.append(dict(spec=json.dumps(self.spec), own={x: getattr(self, x) for x in self.KEPT}, lines=dict(self.lines), sheets={x: getattr(S, x) for x in ("P0", "c", "d", "more", "rest", "bend")}, know={x: dict(k[x]) for x in ("seen", "first", "tips", "pins", "told", "old", "shown", "single", "glued", "ends")}))
        del self.past[:-30]

    def undo(self):
        check(self.past, "Nothing to undo since the last whole")
        p = self.past.pop()
        self.spec, self.lines = json.loads(p["spec"]), p["lines"]
        for x, v in p["own"].items():
            setattr(self, x, v)
        for x, v in p["sheets"].items():
            setattr(self.S, x, v)
        k = 0
        for f in self.S.made.values():
            f.c = self.S.c[k : k + f.n0]
            k += f.n0
        self.know.update(p["know"])
        self.save()

    def key_of(self, n, photo):
        r = self.spec["lines"].get(n)
        check(r is not None, f"No line {n} in draw.json. " + self.like(n))
        own = [k for k in r if isinstance(r[k], list) and (k == photo.replace(".", " ") or k.split()[0] == photo)]
        check(len(own) == 1, f"{n} has clicks in " + (", ".join(k for k in r if k.split()[0] in self.know["cams"]) or "no photo") + (". Say which half: PHOTO.left or PHOTO.right" if len(own) > 1 else ""))
        return own[0]

    def like(self, n):
        import difflib

        return "Lines like it: " + ", ".join(difflib.get_close_matches(n, self.spec["lines"], 4, 0.4) or sorted(self.spec["lines"])[:12])

    def number(self, uv, i):
        i = {"start": 0, "end": len(uv) - 1}.get(str(i), i)
        i = int(i)
        i = i + len(uv) if i < 0 else i
        check(0 <= i < len(uv), f"The clicks are numbered from 0 to {len(uv) - 1}")
        return i

    def shift(self, n, key, i, to):
        """One click elsewhere, and with it what others have clicked on the same corner -> names of the lines"""
        uv = self.spec["lines"][n][key]
        was, photo = np.array(uv[i], float), key.split()[0]
        names = {n}
        if i in (0, len(uv) - 1):
            for m, r in self.spec["lines"].items():
                for k, q in r.items():
                    if m != n and k.split()[0] == photo and isinstance(q, list) and np.ndim(q) == 2:
                        for e in (0, -1):
                            if np.linalg.norm(np.array(q[e], float) - was) < 0.0012 * self.know["sizes"][photo][0]:
                                q[e] = [round(float(x), 2) for x in np.array(q[e], float) + np.asarray(to, float) - was]
                                names.add(m)
        uv[i] = [round(float(x), 2) for x in to]
        return names

    def order(self, words):
        """One order into the clicks -> lines to be read again, lines that turn otherwise, whether everything has to be done anew"""
        what, *a = words
        check(what in ORDERS_, f"{what}: orders are " + ", ".join(ORDERS_))
        L = self.spec["lines"]
        if what in ("move", "nudge", "add"):
            check(len(a) == 5, f"{what} LINE PHOTO CLICK X Y")
            key = self.key_of(a[0], a[1])
            i, x = self.number(L[a[0]][key], a[2]), np.array([float(a[3]), float(a[4])])
            if what == "add":
                L[a[0]][key].insert(i + 1, x.tolist())
                return {a[0]}, set(), False
            return self.shift(a[0], key, i, x if what == "move" else np.array(L[a[0]][key][i], float) + x), set(), False
        if what == "del":
            check(len(a) == 3, "del LINE PHOTO CLICK")
            key = self.key_of(a[0], a[1])
            check(len(L[a[0]][key]) > 2, "A line needs two clicks")
            L[a[0]][key].pop(self.number(L[a[0]][key], a[2]))
            return {a[0]}, set(), False
        if what == "clicks":
            check(len(a) >= 3, "clicks LINE PHOTO [[x,y],..]")
            check(a[0] in L, f"No line {a[0]}. " + self.like(a[0]))
            uv = json.loads(" ".join(a[2:]))
            check(np.ndim(uv) == 2 and np.shape(uv)[1] == 2 and len(uv) > 1, "clicks LINE PHOTO [[x,y],[x,y],..]")
            photo = a[1].replace(".", " ")
            key = next((k for k in L[a[0]] if k.split()[0] == photo.split()[0]), photo)
            fresh = key not in L[a[0]]
            check(not fresh or photo.split()[0] in self.know["cams"], f"{photo}: not among the photos of this desk. Say it with say, and run whole")
            L[a[0]][key] = uv
            return {a[0]}, set(), False
        if what == "turn":
            check(len(a) >= 2, "turn LINE DEG [DEG ..]")
            check(a[0] in L, f"No line {a[0]}. " + self.like(a[0]))
            deg = [float(x) for x in a[1:]]
            L[a[0]]["turn_deg"] = deg[0] if len(deg) == 1 else deg
            return set(), {a[0]}, not any(int(v) in self.S.bend for v in self.S.on.get(a[0], ()))
        if what == "say":
            check(len(a) >= 2, 'say LINE {"kind": "gap", ..}')
            more = json.loads(" ".join(a[1:]))
            check(isinstance(more, dict), "say LINE {..}")
            L[a[0]] = {k: v for k, v in {**L.get(a[0], {}), **more}.items() if v is not None}
            return set(), set(), True
        check(a and a[0] in L, f"No line {a[0] if a else ''}. " + self.like(a[0] if a else ""))
        L.pop(a[0])
        return set(), set(), True

    def take(self, text):
        """Orders as text -> the answer"""
        begun = time.perf_counter()
        try:
            names, turns, anew, out = set(), set(), False, {}
            orders = [shlex.split(x) if "{" not in x and "[" not in x else x.split(None, 3 if x.split()[0] == "clicks" else 2) for x in (y.strip() for y in text.split(";")) if x]
            changing = [o for o in orders if o[0] not in ("look", "tell", "undo", "whole")]
            before = json.dumps(self.spec)
            if changing:
                self.remember()
            try:
                for o in orders:
                    if o[0] == "look":
                        self.look(o[1:])
                    elif o[0] == "undo":
                        self.undo()
                    elif o[0] == "whole":
                        anew = True
                    elif o[0] == "tell":
                        out.setdefault("lines", {})[o[1]] = self.tell(o[1], clicks=True)
                    else:
                        a, b, c = self.order(o)
                        names, turns, anew = names | a, turns | b, anew or c
                if anew:
                    self.whole()
                    self.past, touched = [], names | turns
                    out |= dict(issues=self.issues, plan=str(self.home / "live.json"))
                elif changing:
                    touched = self.change(names, turns)
                    self.save()
                    out |= dict(lines={n: self.tell(n) for n in sorted(touched)}, went_mm=dict(list(self.changed.items())[:12]), still_moving_mm=self.open_mm, pace_s=self.pace)
                else:
                    touched = set()
            except Exception:
                if changing and self.past:
                    self.undo()
                self.spec = json.loads(before)
                self.save()
                raise
            if touched:
                self.now = touched
            if touched or any(o[0] in ("look", "undo", "whole") for o in orders):
                out["picture"] = str(self.picture())
            return dict(status="OK", **out, s=round(time.perf_counter() - begun, 2))
        except Exception as e:
            traceback.print_exc()
            return dict(status="ERROR", reason=str(e)[:600], at=[f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in traceback.extract_tb(e.__traceback__)[-3:]])

    # ------------------------------------------------------------------------------------------------------------ answers
    def tell(self, n, clicks=False):
        """One line in numbers: mm by which the metal passes beside the clicks, how far the sheets on both sides miss each other, degrees asked and given"""
        S, k, out = self.S, self.know, {}
        r = self.lines.get(n, {})
        seq = [int(v) for v in S.on.get(n, ()) if int(v) in S.d]
        if clicks:
            out["clicks"] = {p: uv for p, uv in r.items() if p.split()[0] in k["cams"]}
        Y = np.array([S.P0[v] + S.d[v] for v in seq]) if len(seq) > 1 else self.raw.get(n)
        if Y is None:
            return out
        for p, uv in r.items():
            v = p.split()[0]
            if v not in k["cams"]:
                continue
            cam, size = k["cams"][v], k["sizes"][v]
            q = [fit.shoot(cam, Y * [1, f, 1], size) for f in (1, -1)]
            off = min(([edit.near(x, np.asarray(c, float))[1] for c in uv] for x in q), key=np.median)
            far = np.median(np.linalg.norm(Y / 1000 - cam[3:6], axis=1)) * 1000 / (np.exp(cam[6]) * size[0])
            out.setdefault("beside_clicks_mm", {})[v] = [round(float(np.median(off) * far), 1), round(float(np.max(off) * far), 1)]
        miss = [abs(S.made[g].off(Y[i][None])[0]) / np.linalg.norm(S.made[g].slope(Y[i][None])[0]) for i, v in enumerate(seq) for g in S.of[v]]
        if miss:
            out["sheets_miss_mm"] = round(float(np.max(miss)), 1)
        mine = {v: S.bend[v] for v in seq if v in S.bend}
        if mine:
            all_, S.bend = S.bend, mine
            has = S.turns()
            S.bend = all_
            out["turn_deg"] = dict(asked=round(float(np.median([b[5] for b in mine.values()])), 1), has=[round(float(x), 1) for x in np.percentile(list(has.values()), [10, 50, 90])])
        return out

    def look(self, a):
        k = self.know
        if not a or a[0] == "all":
            self.views = [(v, None) for v in k["cams"]]
        elif a[0] == "auto":
            self.views = None
        else:
            check(a[0] in k["cams"], "Photos: " + ", ".join(k["cams"]))
            check(len(a) in (1, 5), "look PHOTO [x0 y0 x1 y1]")
            self.views = [(a[0], [int(float(x)) for x in a[1:]] or None)]

    def around(self, names):
        """Which photos show these lines best, and where"""
        k, rows = self.know, []
        for v, cam in k["cams"].items():
            size, pts, own = k["sizes"][v], [], 0
            for n in names:
                r = self.lines.get(n, {})
                clicks = [uv for p, uv in r.items() if p.split()[0] == v]
                own += len(clicks) > 0
                pts += [np.asarray(uv, float) for uv in clicks]
            if not pts:
                continue
            p = np.vstack(pts)
            lo, hi = p.min(0), p.max(0)
            mid, half = (lo + hi) / 2, np.maximum((hi - lo) / 2 * 1.25 + 0.03 * size[0], 0.09 * size[0])
            half = np.maximum(half, [half[1] * 1.0, half[0] * 0.45])
            lo, hi = np.maximum(mid - half, 0), np.minimum(mid + half, size)
            rows.append((own, float(np.prod(hi - lo)), v, [int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1])]))
        rows.sort(key=lambda r: (-r[0], -r[1]))
        return [(v, box) for _, _, v, box in rows[:3]]

    def picture(self):
        """Photo with the line on it, the metal, the metal under stripes: one row for each photo"""
        k, s = self.know, dict(points=self.X, tri=self.tri, normal=None, mat=self.mat, names=self.names)
        views = self.views or self.around(self.now) or [(v, None) for v in k["cams"]]
        every = len(views) > 3
        rows = []
        joints = [X for n, X in self.C.items() if not n.startswith(("F_", "C_")) and any(fnmatchcase(n, g) for g in self.plan.get("gaps") or {})]
        s["normal"] = self.N[self.tri].astype(np.float32)
        for v, box in views:
            cam, size, im = k["cams"][v], k["sizes"][v], k["colour"][v]
            box = box or sketch.crop(s, cam, size)
            width = WIDE if not every else WIDE - 160
            look = sketch.shot(s, cam, size, box, width, scale=1)
            b = sketch.drawn_on(sketch.shaded(look, self.names), joints, cam, size, box, look["hide"])
            c = sketch.shaded(look, self.names, stripes=True)
            a = im[box[1] : box[3], box[0] : box[2]]
            a = cv2.resize(a, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_AREA if a.shape[1] > width else cv2.INTER_CUBIC)
            lines = [self.metal_line(n) for n in self.now]
            sketch.drawn_on(a, [X for X in lines if X is not None], cam, size, box, look["hide"], (60, 235, 60), 1)
            cv2.putText(a, f"{v} {box}", (8, 20), 0, 0.5, (0, 0, 0), 3, cv2.LINE_AA), cv2.putText(a, f"{v} {box}", (8, 20), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            rows.append(np.hstack([a, b, c]))
        file = self.folder / "desk.jpg"
        cv2.imwrite(str(file), np.vstack(rows), [1, 90])
        return file

    def metal_line(self, n):
        """Where the line lies on the solved sheets"""
        S = self.S
        seq = [int(v) for v in S.on.get(n, ()) if int(v) in S.d]
        return np.array([S.P0[v] + S.d[v] for v in seq]) if len(seq) > 1 else self.raw.get(n)


ORDERS_ = ("move", "nudge", "add", "del", "clicks", "turn", "say", "drop")
