"""Small checks for the suite driver. Never invoke the full regression from pytest."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_suite
sys.path.pop(0)


@pytest.fixture
def output(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path / "results"


@pytest.mark.parametrize("lean", [False, True])
def test_retention(output, monkeypatch, lean):
    def sample(suite):
        folder = suite.dst / "optical"
        folder.mkdir()
        (folder / "scene.blend").write_bytes(b"scene")
        (folder / "maps.npz").write_bytes(b"maps")
        cmd = [*run_suite.python, "-c", "print('x' * 20000 + 'END'); raise SystemExit(2)"]
        suite.call("optical/registration", cmd, code=2)

    def phases(suite):
        suite.phase(sample)
        assert suite.dst.exists() is not lean

    monkeypatch.setattr(run_suite, "phases", phases)
    run_suite.main([str(output)] + (["--lean"] if lean else []))
    assert list(output.parent.iterdir()) == [output]
    (step,) = json.loads((output / "run.json").read_text())
    assert step["passed"] and step["expected"] == step["observed"] == 2
    log = (output / "optical/registration.log").read_bytes()
    assert log.rstrip().endswith(b"END")
    assert (len(log) == 16384) if lean else (len(log) > 20000)
    assert (output / "optical/scene.blend").exists() is not lean
    assert (output / "optical/maps.npz").exists() is not lean


def test_failed_step(output, monkeypatch):
    def fail(cmd, *, env, stdout, **kwargs):
        folder = Path(cmd[-1])
        assert folder.parent == Path(env["TEMP"]) == Path(env["TMP"]) == Path(env["TMPDIR"])
        assert output not in folder.parents
        folder.mkdir()
        (folder / "scene.blend").touch()
        (folder / "result.json").write_text('{"reason":"invalid scene"}')
        (folder / "blender.log").write_text("native error")
        stdout.write(b"command error")
        return subprocess.CompletedProcess(cmd, 7)

    monkeypatch.setattr(subprocess, "run", fail)
    monkeypatch.setattr(run_suite, "phases", lambda s: s.phase(run_suite.Suite.tool, "fault", "audit"))
    with pytest.raises(RuntimeError, match="fault"):
        run_suite.main(["--lean", str(output)])
    assert list(output.parent.iterdir()) == [output]
    assert sorted(p.name for p in output.iterdir()) == ["failure.log", "fault.log", "run.json"]
    assert (output / "fault.log").read_bytes() == b"command error"
    failure = (output / "failure.log").read_text(encoding="utf8")
    assert "invalid scene" in failure and "native error" in failure and "RuntimeError: fault" in failure
    (step,) = json.loads((output / "run.json").read_text())
    assert not step["passed"] and step["expected"] == 0 and step["observed"] == 7


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt])
def test_exception_cleanup(output, monkeypatch, error):
    def interrupted(suite):
        (suite.dst / "verification").mkdir()
        raise error("review failed")

    monkeypatch.setattr(run_suite, "phases", lambda s: s.phase(interrupted))
    with pytest.raises(error, match="review failed"):
        run_suite.main(["--lean", str(output)])
    assert list(output.parent.iterdir()) == [output]
    assert json.loads((output / "run.json").read_text()) == []
    assert "review failed" in (output / "failure.log").read_text(encoding="utf8")


def test_launch_failure(output, monkeypatch):
    monkeypatch.setattr(
        run_suite, "phases", lambda s: s.phase(run_suite.Suite.call, "missing", [output / "absent.exe"])
    )
    with pytest.raises(FileNotFoundError):
        run_suite.main(["--lean", str(output)])
    assert list(output.parent.iterdir()) == [output]
    (step,) = json.loads((output / "run.json").read_text())
    assert step["observed"] is None and not step["passed"]
    assert "FileNotFoundError" in (output / "failure.log").read_text(encoding="utf8")


def test_existing_directory(output, monkeypatch):
    output.mkdir()
    marker = output / "run.json"
    marker.write_text("keep")
    monkeypatch.setattr(run_suite, "phases", lambda s: pytest.fail("started with existing output"))
    with pytest.raises(FileExistsError):
        run_suite.main(["--lean", str(output)])
    assert marker.read_text() == "keep"
