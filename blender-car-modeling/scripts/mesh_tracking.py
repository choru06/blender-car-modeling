"""Track indexed cage sites through the real Blender modifier stack. In-memory tags only."""

import uuid
from collections import defaultdict
import numpy as np
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform

from quality import check, array
from curve_math import by_length, bezier_samples


def positions(mesh, world, mm):
    data = np.empty(3 * len(mesh.vertices), dtype="f")
    mesh.vertices.foreach_get("co", data)
    return (data.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]) * mm


def seg(points, u):
    pos = u * (len(points) - 1)
    i = min(int(pos), len(points) - 2)
    return points[i] * (i + 1 - pos) + points[i + 1] * (pos - i)


def get_targets(spec, scene, mm):
    rows = list(spec.get("targets", []))
    for chain in spec.get("chains", []):
        ids = chain["vertices"]
        check(
            len(ids) >= 2 and len(set(ids)) == len(ids),
            "Need an ordered open cage edge chain",
        )
        steps = int(chain.get("samples_per_edge", 4))
        check(1 <= steps <= 64, "Invalid chain density")
        if "curve" in chain:
            from qa_native import coords

            (co, l, r), closed = coords(scene.objects[chain["curve"]])
            check(not closed, "Split a closed curve at the intended anchors first")
            path = bezier_samples(co, l, r, False, 64) * mm
        else:
            path = array(chain["points_mm"], (None, 3), "chain guide")
        arc = by_length(path, 1001)
        if chain.get("reverse"):
            arc = arc[::-1]
        anchors = chain.get("parameters", np.linspace(0.0, 1.0, len(ids)))
        check(
            len(anchors) == len(ids)
            and min(anchors) >= 0
            and max(anchors) <= 1
            and np.all(np.diff(anchors) > 0),
            "Specify an ordered guide parameter per vertex",
        )
        for j in range((len(ids) - 1) * steps + 1):
            k = min(j // steps, len(ids) - 2)
            t = j / steps - k
            u = anchors[k] * (1 - t) + anchors[k + 1] * t
            rows.append(
                dict(
                    id=chain["id"] + "-" + str(j),
                    edge=ids[k : k + 2],
                    t=t,
                    target_mm=seg(arc, u),
                    axes=chain.get("axes", "xyz"),
                    tolerance_mm=chain.get("tolerance_mm", spec["tolerance_mm"]),
                    chain=chain["id"],
                )
            )
    checks = list(spec.get("guards", []))
    check(len(rows) > 0, "Provide a point target or chain")
    all_rows = [dict(r, guard=False) for r in rows] + [dict(r, guard=True) for r in checks]
    check(
        len(set(r["id"] for r in all_rows)) == len(all_rows),
        "Target IDs must be unique",
    )
    for r in all_rows:
        check(
            sum(k in r for k in ("vertex", "edge", "surface_mm")) == 1,
            "Use a vertex, edge or surface anchor",
        )
        check(0 <= r.get("t", 0.5) <= 1, "Edge parameter must be in [0,1]")
        if r["guard"]:
            check("target_mm" not in r, "Guards preserve the current site, omit target_mm")
        else:
            r["target_mm"] = array(r["target_mm"], (3,), "target_mm")
        axes = r.get("axes", "xyz")
        check(
            axes and set(axes) <= set("xyz") and len(set(axes)) == len(axes),
            "Invalid axes",
        )
        r["dimensions"] = ["xyz".index(a) for a in axes]
        r["tol"] = float(
            r.get(
                "tolerance_mm",
                spec.get("guard_mm", 0.1) if r["guard"] else spec["tolerance_mm"],
            )
        )
        check(0 < r["tol"] < 1e4, "Tolerance in mm must be positive")
    return all_rows


def triangles(mesh):
    mesh.calc_loop_triangles()
    f = np.empty(3 * len(mesh.loop_triangles), "i")
    mesh.loop_triangles.foreach_get("vertices", f)
    return f.reshape(-1, 3)


class SiteTracker:
    """Anchors never get reselected while the candidate cage moves."""

    def __init__(self, obj, mm, rows, max_pick):
        self.obj = obj
        self.mm = mm
        self.rows = rows
        self.dg = bpy.context.evaluated_depsgraph_get()
        self.me = obj.data
        self.world = np.array(obj.matrix_world)
        self.local = np.array([tuple(v.co) for v in self.me.vertices], dtype="f")
        self.original = positions(self.me, self.world, mm)
        self.base_faces = triangles(self.me)
        self.max_pick = max_pick
        self.tags = []
        self.original_edges = {tuple(sorted(e.vertices)): e.index for e in self.me.edges}
        self.ids = set()
        for r in rows:
            if "edge" in r:
                key = tuple(sorted(r["edge"]))
                check(key in self.original_edges, "No cage edge " + str(key))
                self.ids.update(key)
            elif "vertex" in r:
                self.ids.add(r["vertex"])
        check(
            all(isinstance(i, int) and 0 <= i < len(self.original) for i in self.ids),
            "Bad cage vertex ID",
        )
        check(len(self.ids) <= 2048, "Split large jobs into local patches")
        self.ids = sorted(self.ids)

    def set_local(self, co):
        self.me.vertices.foreach_set("co", np.ascontiguousarray(co, dtype="f").reshape(-1))
        self.me.update()
        self.dg.update()

    def set_world(self, p):
        local = (p / self.mm - self.world[:3, 3]) @ np.linalg.inv(self.world[:3, :3]).T
        same = (p == self.original).all(axis=1)
        local[same] = self.local[same]
        self.set_local(local)

    def tag(self, key, kind, domain, values):
        attr = self.me.attributes.new("_qa_" + uuid.uuid4().hex[:12], kind, domain)
        self.tags.append(attr.name)
        setattr(self, key, attr.name)
        attr.data.foreach_set("value", values)

    def cleanup(self):
        for name in self.tags:
            a = self.me.attributes.get(name)
            if a is not None:
                self.me.attributes.remove(a)
        self.tags.clear()
        self.me.update()
        self.dg.update()

    def __enter__(self):
        try:
            self.prepare()
        except Exception:
            self.cleanup()
            raise
        return self

    def __exit__(self, *exc):
        self.set_local(self.local)
        self.cleanup()

    def prepare(self):
        # Unique points on a unit circle. Interpolated samples have radius <1.
        n = len(self.original)
        angle = np.arange(n) * 2.3999632297
        self.tag("idx", "FLOAT", "POINT", np.arange(n, dtype="f"))
        self.tag("cos", "FLOAT", "POINT", np.cos(angle).astype("f"))
        self.tag("sin", "FLOAT", "POINT", np.sin(angle).astype("f"))
        self.tag("edge", "INT", "EDGE", np.arange(1, len(self.me.edges) + 1, dtype="i"))
        self.me.update()
        self.dg.update()
        ev = self.obj.evaluated_get(self.dg)
        mesh = ev.to_mesh()
        try:
            self.p0 = positions(mesh, np.array(ev.matrix_world), self.mm)
            self.f = triangles(mesh)
            check(len(self.f) > 0, "No evaluated faces")

            def values(name, kind="f"):
                attr = mesh.attributes.get(name)
                check(attr is not None, "Modifier stack discarded cage provenance")
                data = np.empty(len(attr.data), kind)
                attr.data.foreach_get("value", data)
                return data

            ords = values(self.idx)
            uv = np.column_stack((values(self.cos), values(self.sin)))
            valid = (np.abs(ords - np.rint(ords)) < 0.0001) & (np.sum(uv * uv, axis=1) > 0.99999)
            self.keys = {}
            for i in self.ids:
                candidates = np.where(valid & (abs(ords - i) < 0.0001))[0]
                candidates = [
                    int(j)
                    for j in candidates
                    if np.linalg.norm(uv[j] - [np.cos(angle[i]), np.sin(angle[i])]) < 1.0e-4
                ]
                check(
                    candidates,
                    f"No reliable descendant of vertex {i}. Isolate the subdivision stack.",
                )
                self.keys[i] = self.unique(candidates, self.original[i])
            tags = values(self.edge, "i")
            edge_labels = {
                self.original_edges[tuple(sorted(r["edge"]))] + 1 for r in self.rows if "edge" in r
            }
            graphs = {k: defaultdict(set) for k in edge_labels}
            for eidx in np.where(np.isin(tags, list(edge_labels)))[0]:
                i, j = mesh.edges[int(eidx)].vertices
                g = graphs[tags[eidx]]
                g[i].add(j)
                g[j].add(i)
            self.graphs = graphs
            self.cache = {}
            self.samples = []
            self.base = []
            self.controls = []
            self.lookup = None
            for r in self.rows:
                self.site(r)
        finally:
            ev.to_mesh_clear()

    def unique(self, candidates, anchor):
        order = sorted(candidates, key=lambda j: np.linalg.norm(self.p0[j] - anchor))
        if len(order) > 1:
            d = [np.linalg.norm(self.p0[j] - anchor) for j in order]
            check(d[1] - d[0] > 0.02, "Mirrored or duplicated descendants are ambiguous")
        return order[0]

    def chain(self, i, j):
        if (i, j) in self.cache:
            return self.cache[i, j]
        label = self.original_edges[tuple(sorted([i, j]))] + 1
        g = self.graphs[label]
        seq = [self.keys[i]]
        while seq[-1] != self.keys[j]:
            nexts = g[seq[-1]] - set(seq)
            check(
                len(nexts) == 1,
                f"Edge {i}-{j} has ambiguous branches or was consumed by a modifier",
            )
            seq.append(nexts.pop())
        check(len(seq) >= 3, "Missing subdivision segments")
        self.cache[i, j] = seq
        return seq

    def site(self, r):
        if "vertex" in r:
            i = r["vertex"]
            self.samples.append(([self.keys[i]], [1.0]))
            self.base.append(([i], [1.0]))
            if not r["guard"]:
                self.controls.append(i)
        elif "edge" in r:
            i, j = r["edge"]
            seq = self.chain(i, j)
            t = r.get("t", 0.5)
            z = t * (len(seq) - 1)
            k = min(int(z), len(seq) - 2)
            self.samples.append((seq[k : k + 2], [1 - (z - k), z - k]))
            self.base.append(([i, j], [1 - t, t]))
            if not r["guard"]:
                self.controls.extend([i, j])
        else:
            q = array(r["surface_mm"], (3,), "surface_mm")
            pairs = []
            for p, f in ((self.p0, self.f), (self.original, self.base_faces)):
                tree = BVHTree.FromPolygons(p.tolist(), f.tolist(), all_triangles=True)
                hit, _, idx, dist = tree.find_nearest(Vector(q))
                check(
                    hit is not None and (pairs or dist <= self.max_pick),
                    "Surface pick is too far from the evaluated shell",
                )
                ids = f[idx]
                w = barycentric_transform(hit, *map(Vector, p[ids]), *map(Vector, np.eye(3)))
                check(
                    min(w) > -0.001 and abs(sum(w) - 1) < 1.0e-4,
                    "Degenerate surface pick",
                )
                pairs.append((ids, list(w)))
            self.samples.append(pairs[0])
            self.base.append(pairs[1])
            if not r["guard"]:
                self.controls.extend(map(int, pairs[1][0]))

    def evaluate(self, strict=False):
        ev = self.obj.evaluated_get(self.dg)
        me = ev.to_mesh()
        try:
            points = positions(me, np.array(ev.matrix_world), self.mm)
            check(
                len(points) == len(self.p0),
                "Evaluated topology changed during placement",
            )
            if strict:
                check(
                    np.array_equal(triangles(me), self.f),
                    "Evaluated triangles changed, cannot track the same sites",
                )
            return points
        finally:
            ev.to_mesh_clear()

    def values(self, points, base=False):
        s = self.base if base else self.samples
        return np.array([np.array(w) @ points[ids] for ids, w in s])
