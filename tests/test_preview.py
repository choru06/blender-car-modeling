"""A crashing renderer loses the picture, never the measured guides."""

from pathlib import Path
import os, sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender-car-modeling/scripts"))
from preview import picture


def fake(tmp_path, body):
    """A stand-in for blender that behaves the same on Windows and Linux."""
    code = tmp_path / "fake.py"
    code.write_text(body)
    if os.name == "nt":
        exe = tmp_path / "fake.bat"
        exe.write_text(f'@"{sys.executable}" "{code}" %*\n@exit /b %ERRORLEVEL%\n')
    else:
        exe = tmp_path / "fake.sh"
        exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{code}" "$@"\n')
        exe.chmod(0o755)
    return str(exe)


def test_crash_is_reported_and_guides_stay(tmp_path):
    blend = tmp_path / "Guides.blend"
    blend.write_bytes(b"saved")
    reason = picture(fake(tmp_path, "import sys\nsys.exit(11)\n"), blend)
    assert "code 11" in reason and blend.read_bytes() == b"saved"
    assert "No preview" in picture(str(tmp_path / "missing"), blend)


def test_success_is_silent(tmp_path):
    blend = tmp_path / "Guides.blend"
    blend.write_bytes(b"saved")
    exe = fake(tmp_path, "import sys\nopen(sys.argv[-1], 'wb').write(b'png')\n")
    assert picture(exe, blend) is None and (tmp_path / "Guides.png").is_file()
