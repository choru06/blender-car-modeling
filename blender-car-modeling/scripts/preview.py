"""Render the guide picture in its own process. A graphics driver crash must not cost a measurement."""

from pathlib import Path
import subprocess


def picture(exe, blend, timeout=180):
    """Return None when the picture exists, otherwise a short reason. Never raises."""
    blend = Path(blend).resolve()
    target = blend.with_suffix(".png")
    cmd = [exe, "-b", "--factory-startup", "--disable-autoexec", str(blend), "--python-exit-code", "1",
           "-P", str(Path(__file__).resolve()), "--", str(target)]  # fmt: skip
    try:
        with blend.with_suffix(".preview.log").open("w", encoding="utf8") as log:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False).returncode
    except (OSError, subprocess.TimeoutExpired) as exc:
        return "No preview picture: " + type(exc).__name__
    if code or not target.is_file():
        return f"No preview picture. Blender stopped with code {code} while rendering. The saved guides are complete."
    return None


if __name__ == "__main__":
    import sys
    import bpy

    bpy.context.scene.render.filepath = sys.argv[-1]
    bpy.ops.render.render(write_still=True)
