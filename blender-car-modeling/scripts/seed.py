"""A whole car from its dimensions: lines, nodes, panels, gaps and materials, ready for live. Nobody starts from an empty sheet.

The shape is nobody's car. The lower body is one formula (a rounded box in plan whose length and width change with height), bonnet, roof and glass are
plain bowed sheets, and every line is drawn on one of them. So the drawing has no mistake in it: what still looks wrong after live is the fault of the tool.

seed.json: {"kind": "suv", "length": 4300, "width": 1800, "height": 1600, "wheelbase": 2600, "front": 850, "tyre": 690}"""

from fnmatch import fnmatchcase
import json
from pathlib import Path

import numpy as np

import edit
import law
from quality import check, read, write

KINDS = {
    # heights in mm for a car as high as height says; roof_to, glass_to: where roof and rear glass end, mm behind the rear axle
    "suv": dict(length=4350, width=1810, height=1610, wheelbase=2620, front=860, tyre=690, sill=335, floor=235, shoulder=895, belt=1045, rise=55, lip=915, cowl=1055, cowl_at=310, screen=735, roof_to=300, glass_to=640, glass_low=1090, lamp=125, clad=48),
    "hatch": dict(length=4250, width=1790, height=1460, wheelbase=2620, front=880, tyre=635, sill=285, floor=195, shoulder=800, belt=940, rise=60, lip=760, cowl=930, cowl_at=330, screen=790, roof_to=130, glass_to=560, glass_low=985, lamp=125, clad=0),
    "wagon": dict(length=4700, width=1830, height=1470, wheelbase=2800, front=890, tyre=645, sill=285, floor=195, shoulder=800, belt=940, rise=45, lip=770, cowl=930, cowl_at=330, screen=790, roof_to=420, glass_to=760, glass_low=985, lamp=125, clad=0),
}

PLACES = {  # what to click for each name, for whoever has only the photo before him. c at the end: in the middle of the car
    "wf": "front wheel, centre of the hub", "wr": "rear wheel, centre of the hub",
    "awf": "front wheel arch, its highest point where the paint ends", "awr": "rear wheel arch, its highest point where the paint ends",
    "hc": "bonnet, middle of its front edge", "hi": "headlamp, its upper corner toward the middle", "ho": "headlamp, its rearmost corner on the wing", "l1": "headlamp, its lower corner toward the middle", "l3": "headlamp, its lower outer corner",
    "cc": "bonnet, middle of its rear edge", "co": "bonnet, its rear outer corner", "cuc": "windscreen, middle of its lower edge", "cuo": "windscreen, its lower corner", "stc": "windscreen, middle of its upper edge", "sto": "windscreen, its upper corner",
    "rrc": "roof, middle of its rearmost edge: the end of the spoiler, if it has one", "rro": "roof, the corner of that rearmost edge", "dt": "front door, where its front gap meets the window line", "rsf": "front window, its upper front corner at the roof", "rsb": "where the gap between the doors meets the roof",
    "rsc": "rear door window, its upper rear corner at the roof", "bb": "where the gap between the doors crosses the window line", "br": "rear end of the window line", "shf": "shoulder crease at the front gap of the front door", "shm": "shoulder crease at the gap between the doors",
    "dfb": "front door, its lower front corner", "dmb": "lower end of the gap between the doors", "sf": "front wheel arch, where it ends at the sill", "sr": "rear wheel arch, where it begins at the sill", "ar": "front bumper, where paint and cladding end at the wheel arch", "are": "rear bumper, where paint and cladding end at the wheel arch",
    "ai": "front bumper, its lowest corner at the wheel arch", "af1": "sill, its lower front corner", "af2": "sill, its lower rear corner", "ar2": "rear bumper, its lowest corner at the wheel arch", "cbc": "front bumper, middle of its lower edge", "cbr": "rear bumper, middle of its lower edge",
    "gtc": "upper grille, middle of its upper edge", "gt": "upper grille, its upper corner", "gb": "upper grille, its lower corner", "gbc": "upper grille, middle of its lower edge", "atc": "lower grille, middle of its upper edge", "at": "lower grille, its upper corner", "ab": "lower grille, its lower corner", "abc": "lower grille, middle of its lower edge",
    "fti": "fog lamp opening, upper inner corner", "fto": "fog lamp opening, upper outer corner", "fbo": "fog lamp opening, lower outer corner", "fbi": "fog lamp opening, lower inner corner",
    "glc": "rear window, middle of its lower edge", "glo": "rear window, its lower corner", "tto": "tail lamp, its foremost corner on the side", "tbo": "tail lamp, its lower outer corner", "tti": "tail lamp, its upper corner toward the middle", "tbi": "tail lamp, its lower corner toward the middle",
    "gfc": "crease of the tailgate, in the middle", "gfo": "crease of the tailgate, its outer end", "gcc": "tailgate, middle of its lower edge", "gc": "tailgate, its lower corner",
}
PANELS = {
    "Hood1": ["C_Hood: hc > cc", "CowlLow: cc > cw", "HoodRidge: cw > hi", "HoodLip_0: hi > hc"],
    "Hood2": ["HoodRidge: hi > cw", "CowlLow: cw > co", "HoodSide: co > ho", "HoodLip_1: ho > hi"],
    "CowlStrip": ["cc > cuc", "CowlUp: cuc > cuo", "cuo > co", "CowlLow: co > cc"],
    "Screen": ["C_Screen: cuc > stc", "ScreenTop: stc > sto", "ScreenSide: sto > cuo", "CowlUp: cuo > cuc"],
    "Roof": ["C_Roof: stc > rrc", "RoofRear: rrc > rro", "RoofSide: rro > sto", "ScreenTop: sto > stc"],
    "RearGlass": ["C_Glass: rrc > glc", "GlassLow: glc > glo", "GlassSide: glo > rro", "RoofRear: rro > rrc"],
    "Cant1": ["ScreenSide: cuo > sto", "sto > rsf", "DoorTop: rsf > dt", ["Belt: dt > co", "co > cuo"]],
    "Cant2": ["RoofSide: sto > ros", "ros > rsc", "DoorTop: rsc > rsf", "rsf > sto"],
    "Nose": ["HoodLip_0: hc > hi", ["LampF_0: hi > l1", "l1 > gt"], "GrilleTop: gt > gtc", "C_Nose: gtc > hc"],
    "LampF": ["HoodLip_1: hi > ho", "LampF_2: ho > l3", "LampF_1: l3 > l1", "LampF_0: l1 > hi"],
    "Grille": ["GrilleTop: gtc > gt", "GrilleSide: gt > gb", "GrilleLow: gb > gbc", "gbc > gtc"],
    "Bar": ["GrilleLow: gbc > gb", "gb > at", "AirTop: at > atc", "atc > gbc"],
    "Air": ["AirTop: atc > at", "AirSide: at > ab", "AirLow: ab > abc", "abc > atc"],
    "Column": ["l1 > gt", ["GrilleSide: gt > gb", "gb > at", "AirSide: at > ab"], "ab > fbi", ["Fog_3: fbi > fti", "fti > l1"]],
    "Cheek": ["LampF_1: l1 > l3", "l3 > fto", "Fog_0: fto > fti", "fti > l1"],
    "Fog": ["Fog_0: fti > fto", "Fog_1: fto > fbo", "Fog_2: fbo > fbi", "Fog_3: fbi > fti"],
    "CornerF": ["FenderBumper: l3 > fba", "ArchF: fba > ar", "ar > fbo", ["Fog_1: fbo > fto", "fto > l3"]],
    "Chin": [["AirLow: abc > ab", "ab > fbi", "Fog_2: fbi > fbo"], "fbo > ar", "CladTopF: ar > ctc", "ctc > abc"],
    "Fender1": [["HoodSide: ho > co", "Belt: co > dt"], "DoorF: dt > shf", "FenderCrest: shf > l3", "LampF_2: l3 > ho"],
    "Fender2": ["FenderCrest: l3 > shf", "F_arch: shf > aq", "ArchF: aq > fba", "FenderBumper: fba > l3"],
    "Fender3": ["DoorF: shf > dfb", "SillTop: dfb > sf", "ArchF: sf > aq", "F_arch: aq > shf"],
    "DoorF1": ["Belt: dt > bb", "DoorM: bb > shm", "Shoulder: shm > shf", "DoorF: shf > dt"],
    "DoorF2": ["Shoulder: shf > shm", "DoorM: shm > dmb", "SillTop: dmb > dfb", "DoorF: dfb > shf"],
    "DoorR1": ["Belt: bb > br", "DoorR: br > shr", "Shoulder: shr > shm", "DoorM: shm > bb"],
    "DoorR2": ["Shoulder: shm > shr", ["DoorR: shr > dra", "ArchR: dra > sr"], "SillTop: sr > dmb", "DoorM: dmb > shm"],
    "CPost": [["CPillar: br > rsc", "rsc > ros"], "RoofSide: ros > rro", "GlassSide: rro > glo", "F_waist: glo > br"],
    "Quarter1": ["DoorR: shr > br", "F_waist: br > glo", "GateUp: glo > tti", ["TailTop: tti > tto", "ShoulderQ: tto > shr"]],
    "Quarter2": ["ShoulderQ: shr > tto", ["TailOut: tto > tbo", "QuarterGap: tbo > qga"], "ArchR: qga > dra", "DoorR: dra > shr"],
    "TailLamp": ["TailTop: tto > tti", ["TailIn: tti > gfo", "TailIn: gfo > tbi"], "TailLow: tbi > tbo", "TailOut: tbo > tto"],
    "Gate1": ["GlassLow: glc > glo", ["GateUp: glo > tti", "TailIn: tti > gfo"], "GateFold: gfo > gfc", "C_Gate: gfc > glc"],
    "Gate2": ["GateFold: gfc > gfo", ["TailIn: gfo > tbi", "GateSide: tbi > gc"], "GateLow: gc > gcc", "gcc > gfc"],
    "BumperR1": ["QuarterGap: qga > tbo", ["TailLow: tbo > tbi", "GateSide: tbi > gc"], "gc > ck", ["CladTopR: ck > are", "ArchR: are > qga"]],
    "BumperR2": ["GateLow: gcc > gc", "gc > ck", "CladTopR: ck > ckc", "ckc > gcc"],
}
CLAD = {
    "CladNose": ["CladTopF: ctc > ar", "ar > ai", "CladLowF: ai > cbc", "cbc > ctc"],
    "CladF1": ["ArchF: ar > fba", "fba > ab1", "ArchFIn: ab1 > ai", "ai > ar"],
    "CladF2": ["ArchF: fba > aq", "aq > aq1", "ArchFIn: aq1 > ab1", "ab1 > fba"],
    "CladF3": ["ArchF: aq > sf", "sf > as1", "ArchFIn: as1 > aq1", "aq1 > aq"],
    "Rocker": [["as1 > sf", "SillTop: sf > dfb", "SillTop: dfb > dmb", "SillTop: dmb > sr", "sr > as2"], "ArchRIn: as2 > af2", "RockerLow: af2 > af1", "ArchFIn: af1 > as1"],
    "CladR1": ["ArchR: sr > dra", "dra > ad2", "ArchRIn: ad2 > as2", "as2 > sr"],
    "CladR2": ["ArchR: dra > qga", "qga > aq2", "ArchRIn: aq2 > ad2", "ad2 > dra"],
    "CladR3": ["ArchR: qga > are", "are > ae2", "ArchRIn: ae2 > aq2", "aq2 > qga"],
    "CladTail": [["CladTopR: ckc > ck", "CladTopR: ck > are"], ["are > ae2", "ArchRIn: ae2 > ar2"], "CladLowR: ar2 > cbr", "cbr > ckc"],
}
# One width all around, as on every car
FRAMES = {
    "GlassF": {"around": ["DoorTop: dt > rsb", "DoorMU: rsb > bb", "Belt: bb > dt"], "mm": 42, "open": ["Belt"], "corner_mm": 26},
    "GlassR": {"around": ["DoorMU: bb > rsb", "DoorTop: rsb > rsc", "CPillar: rsc > br", "Belt: br > bb"], "mm": 42, "open": ["Belt"], "corner_mm": 26},
}
LOOK = [["Screen", "glass"], ["Glass?Rim*", "gloss black"], ["GlassF", "glass"], ["GlassR", "privacy"], ["RearGlass", "privacy"], ["CowlStrip", "plastic"], ["LampF", "lamp"], ["TailLamp", "red"], ["Grille", "mesh"], ["Air", "mesh"], ["Fog", "mesh"], ["Clad*", "plastic"], ["Rocker", "plastic"], ["*", "paint"]]
FOLDS = {
    "HoodRidge": {"radius_mm": 20, "turn_deg": [4, 6, 5, 2, 0]},
    "HoodLip_*": {"radius_mm": 10},
    "Shoulder": {"radius_mm": 14},
    "ShoulderQ": {"radius_mm": 14},
    "FenderCrest": {"radius_mm": 16, "fade_mm": [120, 0]},
    "GateFold": {"radius_mm": 12},
    "ScreenSide": {"radius_mm": 8},
    "RoofSide": {"radius_mm": 14},
    "RoofRear": {"radius_mm": 8},
    "DoorTop": {"radius_mm": 8},
}
# These lines only cut the finished metal. They say nothing about its shape
CUTS = ["LampF_*", "Grille*", "Air*", "Fog_*", "Tail*", "DoorF", "DoorM", "DoorR", "FenderBumper", "QuarterGap", "GateSide"]
GAPS = {"DoorF": 4, "DoorM": 4, "DoorMU": 4, "DoorR": 4, "SillTop": [5, 10], "HoodSide": 4, "HoodLip_*": [4, 24], "FenderBumper": 3, "GateUp": 4, "GateSide": 4, "GateLow": [5, 12], "QuarterGap": 3}


class Shape:
    """The sheets of the car. x runs back from the middle of the wheelbase, y out to one side, z up from the ground"""

    def __init__(self, d):
        self.__dict__.update(d)
        self.up = d["height"] / KINDS[d["kind"]]["height"]
        self.half = d["width"] / 2
        self.axle = d["wheelbase"] / 2
        self.nose, self.tail = -(self.axle + d["front"]), d["length"] - self.axle - d["front"]
        self.wide = d["width"] / KINDS[d["kind"]]["width"]

    # the lower body -------------------------------------------------------------------------------------------------------------------
    def ends(self, z):
        """Where nose and tail stand at a height, on the middle of the car"""
        m = self.shoulder * 0.62
        f = self.nose + 6.2e-4 * (z - m) ** 2 * (900 / self.shoulder)
        fold = self.fold_at()
        r = self.tail - 4.2e-4 * (z - m) ** 2 - 0.16 * np.maximum(z - fold, 0)
        return f, r

    def fold_at(self):
        return self.shoulder + 0.25 * (self.glass_low - self.shoulder)

    def breadth(self, z, x):
        """Half width at a height: a soft belly, and above the shoulder the metal leans in"""
        s = self.shoulder_at(x)
        low = 38 * (np.maximum(s - z, 0) / 560) ** 2
        high = np.maximum(z - s, 0)
        return self.half - low - 0.30 * high - 0.0007 * high**2

    def shoulder_at(self, x):
        return self.shoulder + 0.3 * self.rise * np.clip(x / self.axle, -1.2, 1.4)

    def side(self, x, z):
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
        f, r = self.ends(z)
        u = np.where(x < 0, x / f, x / r)
        return np.stack([x, self.breadth(z, x) * np.maximum(1 - np.clip(np.abs(u), 0, 1) ** 6, 0) ** (1 / 2.6), z], -1)

    def end(self, y, z, front=True):
        """The place on nose or tail, seen square on"""
        y, z = np.broadcast_arrays(np.asarray(y, float), np.asarray(z, float))
        a = self.ends(z)[0 if front else 1]
        x = a * 0.85
        for _ in range(12):
            b = self.breadth(z, x)
            x = a * np.maximum(1 - np.clip(np.abs(y) / b, 0, 0.9995) ** 2.6, 0) ** (1 / 6)
        return np.stack([x, y, z], -1)

    def around(self, p, q, front=True, bow=0.0, n=80):
        """The line that runs from one place of the body round the corner to another, with even steps in its turn and in height"""
        turn = lambda P: np.arctan2((P[1] / self.breadth(P[2], P[0])) ** 1.3, (abs(P[0]) / abs(self.ends(P[2])[0 if front else 1])) ** 3)
        t = np.linspace(0, 1, n)
        a = turn(p) + (turn(q) - turn(p)) * t
        z = p[2] + (q[2] - p[2]) * t + 4 * bow * t * (1 - t)
        e = self.ends(z)[0 if front else 1]
        x = e * np.cos(a) ** (1 / 3)
        for _ in range(4):
            y = self.breadth(z, x) * np.sin(a) ** (1 / 1.3)
        X = np.stack([x, y, z], 1)
        return pin(X, p, q)

    # the rest ---------------------------------------------------------------------------------------------------------------------------
    def hood(self, x, y):
        a, b = self.nose + 75, -self.axle + self.cowl_at
        t = (x - a) / (b - a)
        return self.lip + (self.cowl - self.lip) * (1.22 * t - 0.22 * t * t) - 34 * (y / 800 / self.wide) ** 2

    def roof(self, x, y):
        a, b = -self.axle + self.cowl_at + self.screen, self.axle + self.roof_to
        t = (x - a) / (b - a)
        return self.height - 38 * (2.0 * t - 0.72) ** 2 - 42 * (y / 600 / self.wide) ** 2

    def belt_at(self, x):
        return self.belt + self.rise * (x + self.axle * 0.62) / (1.62 * self.axle)

    def pane(self, x, z):
        """Side glass and door frames"""
        h = z - self.belt_at(x)
        base = self.side(x, self.belt_at(x))[..., 1]
        return np.stack(np.broadcast_arrays(x, base - 0.27 * h - 1.55e-4 * h**2, z), -1)

    def glass(self, y, t, front=True):
        """Screen or rear glass: t runs from the lower edge (0) to the roof (1)"""
        if front:
            lo, hi, sweep = -self.axle + self.cowl_at + 62, -self.axle + self.cowl_at + self.screen, 150
            z0, z1 = self.cowl + 14, self.roof(hi, 0)
        else:
            lo, hi, sweep = self.axle + self.glass_to, self.axle + self.roof_to, -150
            z0, z1 = self.glass_low, self.roof(hi, 0)
        c = (y / 700 / self.wide) ** 2
        bow = 4 * t * (1 - t)
        return np.stack(np.broadcast_arrays(lo + (hi - lo) * t + sweep * c - (14 if front else -14) * bow, y, z0 + (z1 - z0) * t - c * (30 * t + 6 * (1 - t)) + 14 * bow), -1)


def pin(X, a=None, b=None):
    """Both ends to their nodes, and the little that was missing shared out along the line"""
    t = edit.measure(X)
    t = (t / t[-1])[:, None]
    e, f = (0 if q is None else np.asarray(q, float) - X[i] for q, i in ((a, 0), (b, -1)))
    return X + (1 - t) * e + t * f


def bow2(a, b, up=0.0, n=70):
    """Two numbers per point: straight from a to b, with a calm bow square to it"""
    a, b, t = np.asarray(a, float), np.asarray(b, float), np.linspace(0, 1, n)[:, None]
    d = b - a
    return a + d * t + np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9) * up * 4 * t * (1 - t)


def draw(d):
    """Lines and nodes of the car"""
    S, L, N = Shape(d), {}, {}
    w, s, ax = S.wide, S.shoulder, S.axle
    k = s / 895  # everything below the shoulder keeps its share of the height
    low = lambda z: S.floor + (z - 235) * (s - S.floor) / (895 - 235)
    side = lambda *p, up=0.0: S.side(*bow2(*p, up=up).T)
    end = lambda p, q, front=True, up=0.0: S.end(*bow2(p, q, up=up).T, front=front)

    # bonnet and nose
    def meet(y):  # the bonnet runs into the nose there
        lo, hi = np.full_like(y, S.lip - 120), np.full_like(y, S.lip + 160)
        for _ in range(40):
            z = (lo + hi) / 2
            over = z > S.hood(S.end(y, z)[..., 0], y)
            lo, hi = np.where(over, lo, z), np.where(over, z, hi)
        return S.end(y, (lo + hi) / 2)

    lip = meet(np.linspace(0, 0.885 * S.half, 160))
    i = int(np.searchsorted(lip[:, 1], 0.475 * S.half))
    L["HoodLip_0"], L["HoodLip_1"] = lip[: i + 1], lip[i:]
    N.update(hc=lip[0], hi=lip[i], ho=lip[-1])
    xo = -ax + S.cowl_at + 165  # the belt, the bonnet and the screen meet in one place
    co = S.side(xo, S.belt_at(xo))
    y = np.linspace(0, co[1], 90)
    x = xo - 165 + 165 * (y / co[1]) ** 2
    L["CowlLow"] = pin(np.stack([x, y, S.hood(x, y)], 1), None, co)
    N["cc"], N["co"] = L["CowlLow"][0], L["CowlLow"][-1]
    t = np.linspace(0, 1, 70)
    a, b = N["ho"], N["co"]
    y = a[1] + (b[1] - a[1]) * t + 14 * 4 * t * (1 - t)
    x = a[0] + (b[0] - a[0]) * t
    L["HoodSide"] = np.stack([x, y, S.hood(x, y)], 1)
    L["HoodSide"] = pin(L["HoodSide"], a, b)
    j = int(np.abs(L["CowlLow"][:, 1] - 0.62 * S.half).argmin())
    N["cw"] = L["CowlLow"][j]
    a, b = N["hi"], N["cw"]
    y, x = a[1] + (b[1] - a[1]) * t - 10 * 4 * t * (1 - t), a[0] + (b[0] - a[0]) * t
    L["HoodRidge"] = np.stack([x, y, S.hood(x, y)], 1)
    L["HoodRidge"] = pin(L["HoodRidge"], a, b)
    x = np.linspace(N["hc"][0], N["cc"][0], 60)
    L["C_Hood"] = np.stack([x, 0 * x, S.hood(x, 0 * x)], 1)
    L["C_Hood"] = pin(L["C_Hood"], N["hc"], N["cc"])

    # the face
    zl = N["hi"][2] - S.lamp * k
    l1 = S.end(0.49 * S.half, zl)
    l3 = S.side(-ax - 0.415 * d["tyre"], zl + 10)
    N.update(l1=l1, l3=l3)
    L["LampF_0"] = end((N["hi"][1], N["hi"][2]), (l1[1], l1[2]))
    L["LampF_1"] = S.around(l3, l1, bow=-10)
    L["LampF_2"] = S.around(N["ho"], l3)
    gt, gb = (0.405 * S.half, zl + 4), (0.36 * S.half, low(640))
    L["GrilleTop"] = end((0, zl + 9), gt)
    L["GrilleSide"] = end(gt, gb)
    L["GrilleLow"] = end(gb, (0, low(632)))
    at, ab = (0.43 * S.half, low(566)), (0.50 * S.half, low(462))
    L["AirTop"], L["AirSide"], L["AirLow"] = end((0, low(570)), at), end(at, ab), end(ab, (0, low(456)))
    fti, fto = S.end(0.64 * S.half, low(652)), S.side(-ax - 0.70 * d["tyre"], low(664))
    fbi, fbo = S.end(0.66 * S.half, low(520)), S.side(-ax - 0.715 * d["tyre"], low(530))
    L["Fog_0"], L["Fog_1"], L["Fog_2"], L["Fog_3"] = S.around(fti, fto), S.around(fto, fbo), S.around(fbo, fbi), S.around(fbi, fti)
    for n, q in dict(gtc=("GrilleTop", 0), gt=("GrilleSide", 0), gb=("GrilleSide", -1), gbc=("GrilleLow", -1), atc=("AirTop", 0), at=("AirSide", 0), ab=("AirSide", -1), abc=("AirLow", -1), fti=("Fog_0", 0), fto=("Fog_1", 0), fbo=("Fog_2", 0), fbi=("Fog_3", 0)).items():
        N[n] = L[q[0]][q[1]]
    z = np.linspace(N["gtc"][2], N["hc"][2], 30)
    L["C_Nose"] = S.end(0 * z, z)

    # wheel openings
    clad = d["clad"]
    R, r0 = d["tyre"] / 2 + 34 + clad, d["tyre"] / 2
    ctop = low(392) if clad else low(300)

    def arch(cx, R, a, b, n=160):
        g = np.radians(np.linspace(a, b, n))
        return S.side(cx + R * np.cos(g), r0 + R * np.sin(g))

    down = lambda R, z: np.degrees(np.arcsin(np.clip((z - r0) / R, -1, 1)))
    f0, f1 = 180 - down(R, ctop), down(R, S.sill)
    L["ArchF"] = arch(-ax, R, f0, f1)
    L["ArchR"] = arch(ax, R, 180 - f1, down(R, ctop))
    at_ = lambda cx, g, R=R: S.side(cx + R * np.cos(np.radians(g)), r0 + R * np.sin(np.radians(g)))
    N.update(ar=L["ArchF"][0], sf=L["ArchF"][-1], sr=L["ArchR"][0], are=L["ArchR"][-1], fba=at_(-ax, 129), aq=at_(-ax, 47), dra=at_(ax, 107), qga=at_(ax, 36))
    L["FenderBumper"] = side((l3[0], l3[2]), (N["fba"][0], N["fba"][2]), up=-4)

    # belt, shoulder, doors
    dt, bb, br = max(-ax + 1.41 * R, xo + 120), 0.165 * ax, 0.945 * ax  # the door begins behind the wheel and behind the foot of the pillar
    x = np.r_[np.linspace(N["co"][0], dt, 30)[:-1], np.linspace(dt, br, 90)]
    q = S.side(x, S.belt_at(x))
    q[0] = N["co"]
    L["Belt"] = q
    on = lambda n, x: np.array([np.interp(x, L[n][:, 0], c) for c in L[n].T])
    N.update(dt=on("Belt", dt), bb=on("Belt", bb), br=L["Belt"][-1])
    x = np.linspace(dt - 6, 0.955 * ax, 90)
    L["Shoulder"] = S.side(x, S.shoulder_at(x))
    N.update(shf=L["Shoulder"][0], shr=L["Shoulder"][-1], shm=on("Shoulder", bb - 8))
    p = lambda n: (N[n][0], N[n][2])
    L["FenderCrest"] = side(p("l3"), p("shf"), up=16)
    N["dfb"], N["dmb"] = S.side(dt + 14, S.sill), S.side(bb - 34, S.sill)
    bent = lambda *names: np.vstack([L[names[0]]] + [L[m][1:] for m in names[1:]])
    curve = lambda pts, n=90: (lambda q, v: S.side(*[np.polyval(np.polyfit(v, c, len(pts) - 1), np.linspace(0, 1, n)) for c in np.array(q, float).T]))(pts, np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.array(pts, float), axis=0), axis=1))] / np.linalg.norm(np.diff(np.array(pts, float), axis=0), axis=1).sum())
    L["DoorF"] = curve([p("dt"), p("shf"), p("dfb")])
    L["DoorM"] = curve([p("bb"), p("shm"), p("dmb")])
    L["DoorR"] = curve([p("br"), p("shr"), p("dra")])
    for n, a in (("DoorF", "dt"), ("DoorM", "bb"), ("DoorR", "br")):
        L[n] = pin(L[n], N[a])
    x = np.linspace(N["sf"][0], N["sr"][0], 90)
    L["SillTop"] = S.side(x, 0 * x + S.sill)
    L["F_arch"] = side(p("shf"), p("aq"))

    # glass house
    v = np.linspace(0, 1, 60)
    foot = N["co"] + [62, -14, 16]
    top = 0.655 * S.half
    y = foot[1] + (top - foot[1]) * v + 16 * 4 * v * (1 - v)
    q = S.glass(y, v)
    q += (1 - v)[:, None] * (foot - q[0])
    L["ScreenSide"] = q
    y = np.linspace(0, q[-1, 1], 50)
    x = S.glass(y, np.ones(50))
    x[:, 2] += (S.roof(x[:, 0], y) - x[:, 2])
    x += (y / y[-1])[:, None] ** 2 * (q[-1] - x[-1])
    L["ScreenTop"] = x
    y = np.linspace(0, foot[1], 60)
    x = S.glass(y, 0 * y)
    x += (y / y[-1])[:, None] ** 2 * (foot - x[-1])
    L["CowlUp"] = x
    N.update(cuc=L["CowlUp"][0], cuo=L["CowlUp"][-1], stc=L["ScreenTop"][0], sto=L["ScreenTop"][-1])
    L["C_Screen"] = S.glass(0 * v, v)
    L["C_Screen"] = pin(L["C_Screen"], N["cuc"], N["stc"])
    y = np.linspace(0, top - 8, 50)
    x = ax + S.roof_to - 70 * (y / 600 / w) ** 2
    L["RoofRear"] = np.stack([x, y, S.roof(x, y)], 1)
    N.update(rrc=L["RoofRear"][0], rro=L["RoofRear"][-1])
    x = np.linspace(N["stc"][0], N["rrc"][0], 60)
    L["C_Roof"] = np.stack([x, 0 * x, S.roof(x, 0 * x)], 1)
    L["C_Roof"] = pin(L["C_Roof"], N["stc"], N["rrc"])
    a, b = N["sto"], N["rro"]
    x, y = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t + 22 * 4 * t * (1 - t)
    L["RoofSide"] = np.stack([x, y, S.roof(x, y)], 1)
    L["RoofSide"] += (1 - t)[:, None] ** 8 * (a - L["RoofSide"][0]) + t[:, None] ** 8 * (b - L["RoofSide"][-1])

    # the door frames follow the pillars and the roof at one distance
    drop = 58
    head = L["RoofSide"]
    rsf = np.array([N["sto"][0] + 118, head[:, 2].max() - drop - 10])
    rsc = np.array([0.80 * ax, np.interp(0.80 * ax, head[:, 0], head[:, 2]) - drop - 8])
    a = np.array(p("dt"))
    up_ = bow2(a, rsf, up=22, n=60)
    along = bow2(rsf, rsc, up=0, n=70)
    along[:, 1] = np.interp(along[:, 0], head[:, 0], head[:, 2]) - drop - 10 * (1 - np.linspace(0, 1, 70)) - 8 * np.linspace(0, 1, 70)
    turned = rounded(np.vstack([up_, along[1:]]), len(up_) - 1, 130)
    L["DoorTop"] = S.pane(turned[:, 0], turned[:, 1])
    L["DoorTop"] = pin(L["DoorTop"], N["dt"])
    near = lambda n, x: L[n][int(np.abs(L[n][:, 0] - x).argmin())]
    N.update(rsf=near("DoorTop", rsf[0] - 4), rsb=near("DoorTop", bb + 30), rsc=L["DoorTop"][-1])
    N["ros"] = near("RoofSide", N["rsc"][0] + 25)
    flat = lambda q: S.pane(q[:, 0], q[:, 1])
    L["DoorMU"] = flat(bow2(p("bb"), p("rsb"), up=3))
    L["CPillar"] = flat(bow2(p("rsc"), p("br"), up=10))
    for n, (a, b) in dict(DoorMU=("bb", "rsb"), CPillar=("rsc", "br")).items():
        L[n] = pin(L[n], N[a], N[b])
    # the tail
    glo_y = 0.70 * S.half
    y = np.linspace(0, glo_y, 60)
    L["GlassLow"] = S.glass(y, 0 * y, False)
    y = glo_y + (N["rro"][1] - glo_y) * v + 12 * 4 * v * (1 - v)
    q = S.glass(y, v, False)
    q += v[:, None] ** 2 * (N["rro"] - q[-1])
    L["GlassSide"] = q[::-1]
    N.update(glc=L["GlassLow"][0], glo=L["GlassLow"][-1])
    a, b = N["br"], N["glo"]
    m = np.array([a[0] + 0.72 * (b[0] - a[0]), a[1] - 6, (a[2] + b[2]) / 2 + 4])
    L["F_waist"] = a * (1 - t[:, None]) ** 2 + 2 * m * t[:, None] * (1 - t[:, None]) + b * t[:, None] ** 2
    L["C_Glass"] = S.glass(0 * v, 1 - v, False)
    L["C_Glass"] = pin(L["C_Glass"], N["rrc"], N["glc"])
    zt, zb = s + 88 * k, s - 104 * k
    tti, tbi = S.end(0.675 * S.half, zt, False), S.end(0.665 * S.half, zb, False)
    tto, tbo = S.side(ax + 0.47 * d["tyre"], S.shoulder_at(ax + 0.47 * d["tyre"])), S.side(ax + 0.60 * d["tyre"], zb + 8)
    N.update(tti=tti, tbi=tbi, tto=tto, tbo=tbo)
    L["TailTop"], L["TailLow"] = S.around(tto, tti, False, 6), S.around(tbi, tbo, False, -4)
    L["TailOut"] = side((tbo[0], tbo[2]), (tto[0], tto[2]), up=-6)
    L["TailIn"] = end((tti[1], tti[2]), (tbi[1], tbi[2]), False, up=5)
    a = N["glo"]
    L["GateUp"] = np.stack([a[i] + (tti[i] - a[i]) * t for i in range(3)], 1)
    zf = S.fold_at()
    N["gfo"] = L["TailIn"][int(np.abs(L["TailIn"][:, 2] - zf + 4).argmin())]
    L["GateFold"] = end((0, zf), (N["gfo"][1], N["gfo"][2]), False)
    gc = (0.645 * S.half, low(640))
    L["GateSide"] = end((tbi[1], tbi[2]), gc, False)
    L["GateLow"] = end(gc, (0, low(636)), False)
    N.update(gfc=L["GateFold"][0], gc=L["GateSide"][-1], gcc=L["GateLow"][-1])
    x = np.linspace(N["gfc"][2], N["glc"][2], 30)
    q = S.end(0 * x, x, False)
    q += ((x - x[0]) / (x[-1] - x[0]))[:, None] * (N["glc"] - q[-1])
    L["C_Gate"] = q
    L["ShoulderQ"] = side(p("shr"), p("tto"), up=2)
    L["QuarterGap"] = side(p("tbo"), p("qga"), up=4)
    ckc = S.end(0, ctop, False)
    L["CladTopR"] = S.around(ckc, N["are"], False)
    N.update(ckc=ckc, ck=L["CladTopR"][int(np.abs(L["CladTopR"][:, 1] - 0.655 * S.half).argmin())])
    ctc = S.end(0, ctop - 14)
    L["CladTopF"] = S.around(ctc, N["ar"])
    N["ctc"] = ctc

    panels = dict(PANELS)
    look = [list(r) for r in LOOK]
    if clad:
        Ri = R - clad
        L["ArchFIn"] = arch(-ax, Ri, 180 - down(Ri, S.floor), down(Ri, S.floor))
        L["ArchRIn"] = arch(ax, Ri, 180 - down(Ri, S.floor), down(Ri, S.floor))
        go = lambda n, p: L[n][int(np.linalg.norm(L[n] - p, axis=1).argmin())]
        N.update(ai=L["ArchFIn"][0], af1=L["ArchFIn"][-1], af2=L["ArchRIn"][0], ar2=L["ArchRIn"][-1], ab1=go("ArchFIn", N["fba"]), aq1=go("ArchFIn", N["aq"]), as1=go("ArchFIn", N["sf"]), as2=go("ArchRIn", N["sr"]), ad2=go("ArchRIn", N["dra"]), aq2=go("ArchRIn", N["qga"]), ae2=go("ArchRIn", N["are"]))
        x = np.linspace(N["af2"][0], N["af1"][0], 60)
        L["RockerLow"] = S.side(x, 0 * x + S.floor)
        L["CladLowF"], L["CladLowR"] = S.around(S.end(0, S.floor), N["ai"]), S.around(S.end(0, S.floor, False), N["ar2"], False)
        N.update(cbc=L["CladLowF"][0], cbr=L["CladLowR"][0])
        panels |= CLAD
    for n in L:
        L[n] = law.even(L[n], max(24, int(edit.measure(L[n])[-1] / 12)))
        if np.abs(L[n][:, 1]).max() < 1e-6 or n.startswith("C_"):
            L[n][:, 1] = 0
    return L, {n: q for n, q in N.items() if used(n, panels)}, panels, look


BODY = ["Cheek", "CornerF", "Column", "Bar", "Chin", "Nose", "Grille", "Air", "Fog", "Fender2", "Fender3", "Door*", "Quarter2", "TailLamp", "BumperR?", "Gate2", "Clad*", "Rocker"]


def metal(d, L, N, panels, step=65.0):
    """The finished sheets as points, for every panel: {pattern of panel names: [[x, y, z], ..]}. Whatever is cut out of the car later, this is what it is cut out of"""
    import cv2
    from scipy.interpolate import RBFInterpolator

    from casing import between
    from form import Flat

    S, out = Shape(d), {}

    def on_body(P, way):
        """Down on the lower body, square to the panel"""

        def off(p):
            f, r = S.ends(p[:, 2])
            u = np.where(p[:, 0] < 0, p[:, 0] / f, p[:, 0] / r)
            return np.abs(u) ** 6 + (np.abs(p[:, 1]) / S.breadth(p[:, 2], p[:, 0])) ** 2.6 - 1

        for _ in range(25):
            here, slope = off(P), (off(P + way) - off(P - way)) / 2
            P = P - (np.clip(here / np.where(np.abs(slope) < 1e-6, 1e-6, slope), -12, 12))[:, None] * way
        return P

    def on_glass(P, front):
        t = np.linspace(-0.05, 1.05, 111)
        X = np.stack([S.glass(P[:, 1], np.full(len(P), x), front) for x in t])
        at = np.array([np.interp(z, X[:, i, 2], t) for i, z in enumerate(P[:, 2])])
        return S.glass(P[:, 1], at, front)

    for name, sides in {**panels, **{f + "*": FRAMES[f]["around"] for f in FRAMES}}.items():
        loop = []
        for x in (x for s in sides for x in (s if isinstance(s, list) else [s])):
            n, _, ab = x.rpartition(":")
            a, b = (N[q.strip()] for q in ab.split(">"))
            loop.append(between(L[n.strip()], a, b)[:-1] if n.strip() else np.linspace(a, b, max(3, int(np.linalg.norm(b - a) / 15)))[:-1])
        loop = np.vstack(loop)
        m = loop.mean(0)
        way = sum(np.cross(a - m, b - m) for a, b in zip(loop, np.roll(loop, -1, 0)))
        flat = Flat(P=loop, way=way)
        uv, h = flat(loop)
        lo, hi = uv.min(0), uv.max(0)
        g = np.stack(np.meshgrid(*[np.linspace(a, b, max(3, int((b - a) / step) + 2)) for a, b in zip(lo, hi)]), -1).reshape(-1, 2)
        ring = uv.astype(np.float32).reshape(-1, 1, 2)
        g = np.array([p for p in g if cv2.pointPolygonTest(ring, (float(p[0]), float(p[1])), True) > 6.0]).reshape(-1, 2)
        some = np.linspace(0, len(uv) - 1, min(len(uv), 160)).astype(int)
        q = np.vstack([uv[some], g])
        calm = RBFInterpolator(*_apart(uv[some], h[some]), kernel="thin_plate_spline", smoothing=1.0)(q)
        P = np.column_stack([q, calm]) @ flat.R + flat.at
        if any(fnmatchcase(name, k) for k in BODY):
            P = on_body(P, flat.R[2])
        elif name in ("Hood1", "Hood2"):
            P[:, 2] = S.hood(P[:, 0], P[:, 1])
        elif name == "Roof":
            P[:, 2] = S.roof(P[:, 0], P[:, 1])
        elif name in ("Screen", "RearGlass"):
            P = on_glass(P, name == "Screen")
        elif name.startswith("GlassF") or name.startswith("GlassR"):
            P = S.pane(P[:, 0], P[:, 2])
        out[name] = P
    return out


def _apart(uv, h, near=4.0):
    """No two places the same"""
    keep = []
    for i, p in enumerate(uv):
        if all(np.linalg.norm(p - uv[j]) > near for j in keep):
            keep.append(i)
    return uv[keep], h[keep]


def used(n, panels):
    text = json.dumps([panels, FRAMES])
    return any(f"{a}{n}{b}" in text for a in (" ", '"') for b in (" ", '"'))


def rounded(q, i, r):
    """A drawn corner gets its radius"""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    t = np.linspace(0, 1, 40)[:, None]
    a, b = (np.array([np.interp(s[i] + e, s, c) for c in q.T]) for e in (-r, r))
    arc = a * (1 - t) ** 2 + 2 * q[i] * t * (1 - t) + b * t**2
    return np.vstack([q[s < s[i] - r], arc, q[s > s[i] + r]])


def chart(L, N, k=0.36):
    """All nodes with their names, seen from the side, the front, the rear and above, so an agent knows what to click"""
    import cv2

    out = []
    for name, (a, b), sa, keep in (("side", (0, 2), -1, lambda p, n: True), ("front", (1, 2), 1, lambda p, n: p[0] < -900), ("rear", (1, 2), 1, lambda p, n: p[0] > 900), ("top", (0, 1), -1, lambda p, n: True)):
        P = np.vstack(list(L.values()))
        z = k * (1.0 if name in ("side", "top") else 2.1)
        lo, hi = np.array([P[:, a].min(), P[:, b].min()]) - 60, np.array([P[:, a].max(), P[:, b].max()]) + 60
        size = ((hi - lo) * z).astype(int)
        im = np.full((size[1], size[0], 3), 255, np.uint8)
        px = lambda X: np.stack([(X[:, a] - lo[0]) * z, (hi[1] - X[:, b]) * z], 1)
        for n, X in L.items():
            if keep(X.mean(0), n) and not n.startswith("F_"):
                cv2.polylines(im, [np.round(px(X) * 8).astype(int).reshape(-1, 1, 2)], False, (190, 170, 150), 1, cv2.LINE_AA, 3)
        for n, p in N.items():
            if keep(p, n):
                u = px(np.asarray(p)[None])[0]
                cv2.circle(im, (int(u[0]), int(u[1])), 3, (0, 0, 220), -1, cv2.LINE_AA)
                cv2.putText(im, n, (int(u[0]) + 4, int(u[1]) - 4), 0, 0.42, (120, 20, 0), 1, cv2.LINE_AA)
        cv2.putText(im, name, (8, 18), 0, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        out.append(im)
    w = max(o.shape[1] for o in out)
    return np.vstack([np.pad(o, ((0, 8), (0, w - o.shape[1]), (0, 0)), constant_values=255) for o in out])


def plan(spec):
    kind = spec.get("kind", "suv")
    check(kind in KINDS, "kind: " + ", ".join(KINDS))
    own = KINDS[kind]
    d = dict(own, kind=kind)
    unknown = set(spec) - set(own) - {"kind"}
    check(not unknown, "seed knows " + ", ".join(own) + ", not " + ", ".join(sorted(unknown)))
    # heights follow the height of the car unless they are given
    tall = float(spec.get("height", own["height"])) / own["height"]
    for n in ("shoulder", "belt", "lip", "cowl", "glass_low"):
        d[n] = own[n] * tall
    d.update({n: float(v) for n, v in spec.items() if n != "kind"})
    check(d["front"] + d["wheelbase"] < d["length"] - 400, "length, wheelbase and front (nose to front axle) do not fit together")
    return d


def live_of(d, L, N, panels, look):
    """Everything live needs to build it"""
    return dict(lines="lines.json", weld_mm=0, nodes={n: np.round(p, 3).tolist() for n, p in N.items()}, panels=panels, folds=dict(FOLDS), frames=FRAMES, look=look, gaps=GAPS, even_mm=90, level=2, joint_mm=3, surface={"light": 0, "fixed": ["*"], "cuts": CUTS, "metal": "metal.json"})


def run(src, dst):
    import cv2

    src, dst = Path(src), Path(dst)
    spec = read(src)
    d = plan(spec)
    L, N, panels, look = draw(d)
    dst.mkdir(parents=True, exist_ok=True)
    write(dst / "lines.json", {n: X.round(3).tolist() for n, X in L.items()})
    live = live_of(d, L, N, panels, look)
    write(dst / "metal.json", {p: X.round(2).tolist() for p, X in metal(d, L, N, panels).items()})
    write(dst / "live.json", live)
    write(dst / "shape.json", d)
    write(dst / "places.json", {n: PLACES[n] for n in (*N, "wf", "wr", "awf", "awr") if n in PLACES})
    cv2.imwrite(str(dst / "nodes.png"), chart(L, N))
    brief = dict(kind=d["kind"], lines=len(L), nodes=len(N), panels=len(panels), look_at="nodes.png", next="Name the places of places.json in the photos, then fit")
    out = dict(status="INFO", scope="A neutral car with the given dimensions. Its shape is invented, only its size is yours", brief=brief, issues=[])
    write(dst / "report.json", out)
    return out


if __name__ == "__main__":
    import sys

    print(json.dumps(run(*sys.argv[1:3])["brief"]))
