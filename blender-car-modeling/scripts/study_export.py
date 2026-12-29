"""Host-side handoff for Study.save_blend. No photos, held marks or mirrored copies."""

import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from quality import check


def _name(value):
    check(
        isinstance(value, str) and value.strip() and value.isprintable()
        and len(value.encode("utf8")) <= 255 and value not in (".", "..")
        and not any(c in value for c in "/\\:"),
        f"Expected a short, printable Blender label, got {value!r}",
    )
    return value


def _palette(palette):
    out = {}
    if palette is None:
        return out
    check(isinstance(palette, dict), "Supply a dictionary of material overrides")
    for key, value in palette.items():
        item = out[_name(key)] = {}
        if not isinstance(value, dict):
            value = {"rgb": value}
        check(value and set(value) <= {"rgb", "metallic", "roughness", "emission"}, key + ": invalid palette keys")
        for field, v in value.items():
            a = np.asarray(v)
            check(
                a.shape == ((3,) if field == "rgb" else ()) and a.dtype.kind in "uif"
                and np.isfinite(a).all() and (a >= 0).all() and (field == "emission" or (a <= 1).all()),
                key + ": invalid " + field,
            )
            item[field] = a.astype(float).tolist()
    return out


def _guides(study, bounds):
    names = {
        k for k, v in study._views.items()
        if v.get("use") != "check" and (v.get("camera") or v.get("ortho"))
    }
    if not names:
        return []
    guides = []
    for name, cam, _, _, _ in study._guides(names):
        g = dict(name=_name(name), size=cam.size, principal=cam.origin.tolist())
        if cam.kind:
            # Image Y points down. The third ortho axis points towards the viewer.
            pose = np.eye(4)
            pose[:3, :3] = cam.axes.T * [1, -1, 1]
            # Stay just beyond the mesh to limit float32 rotation error in pixel space.
            distance = (bounds @ cam.axes[2]).max() / 1000 + 2
            pose[:3, 3] = cam.axes[2] * distance
            g.update(matrix=pose.tolist(), scale=cam.size[0] / (1000 * cam.scale[0]),
                     aspect=cam.scale[0] / cam.scale[1])
        else:
            g.update(matrix=cam.pose["matrix_world"], lens=36 * cam.f / cam.size[0])
        guides.append(g)
    return guides


def _archive(study, path, palette, *, uv="grid", rig=None):
    check(isinstance(uv, str) and uv in ("grid", "charts"), "uv must be 'grid' or 'charts'")
    packed = study._packed()
    points, faces = packed["points"], packed["quads"]
    arrays, parts = {}, []
    v = f = 0
    for part in study._parts.values():
        n, m = len(part.points), len(part.quads)
        # Study.add reserves '~' exclusively for its generated reflected partner.
        if not part.name.endswith("~"):
            i = len(parts)
            arrays[f"p{i}"] = points[v : v + n]
            arrays[f"q{i}"] = faces[f : f + m] - v
            parts.append(
                dict(name=_name(part.name), role=_name(part.role), owner=_name(part.owner),
                     material=_name(part.material), smooth=part.smooth, mirror=part.name + "~" in study._parts)
            )
        v += n
        f += m
    check((v, f) == (len(points), len(faces)), "Study changed during export")
    bounds = np.stack([points.min(0), points.max(0)])
    meta = dict(parts=parts, uv=uv, palette=_palette(palette), guides=_guides(study, bounds), bounds=bounds.tolist())
    if rig is not None:
        recipe, variants = rig
        meta["recipe"] = recipe
        meta["motion"] = {}
        for label, motions in variants.items():
            group = meta["motion"][label] = {}
            for name, delta in motions.items():
                key = f"d{len(arrays)}"
                arrays[key] = delta
                group[name] = key
    np.savez(path, study=json.dumps(meta, allow_nan=False), **arrays)


def save(study, path, palette, blender, *, uv="grid", rig=None):
    dest = Path(path)
    check(dest.suffix.lower() == ".blend" and ":" not in dest.name, "Choose a fresh .blend path")
    if hasattr(os.path, "isreserved"):
        check(not os.path.isreserved(dest.name), "Reserved filename")
    dest = dest.parent.resolve(strict=True) / dest.name
    check(not dest.is_symlink() and not dest.exists(), "Expected a fresh .blend path")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        mesh, scene = Path(tmp) / "study.npz", Path(tmp) / "scene.blend"
        _archive(study, mesh, palette, uv=uv, rig=rig)
        result = subprocess.run(
            [blender, "--background", "--factory-startup", "--disable-autoexec", "--offline-mode",
             "--python-exit-code", "1", "--python", Path(__file__).with_name("shape_scene.py"),
             "--", "study", mesh, scene],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
        )
        if result.returncode or not scene.is_file() or not scene.stat().st_size:
            raise RuntimeError(f"Blender Study export failed ({result.returncode})\n{result.stdout[-1800:]}")
        # Publish on the same filesystem without ever replacing a racing writer.
        if os.name == "nt":
            scene.rename(dest)
        else:
            dest.hardlink_to(scene)
    return dest
