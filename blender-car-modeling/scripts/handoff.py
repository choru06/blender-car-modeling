"""Package one unchanged local draft and its visible review. No upload or approval."""

from pathlib import Path
import hashlib
from zipfile import ZipFile, ZIP_DEFLATED
from quality import check, file_id, flag, read, write


def run(src, dest):
    root = src if src.is_dir() else src.parent
    check(src.is_dir() or src.name == "run.json", "Supply an iterate revision folder or its run.json")
    record = read(root / "run.json")
    items = {Path(k).as_posix(): v for k, v in record["outputs"].items()}
    for name in ("Draft.blend", "review.html", "queue.json", "report.json", "result.json"):
        check(name in items, "Run iterate to completion before creating a review package")
    for name, sha in items.items():
        path = root / name
        check(
            path.resolve().is_relative_to(root.resolve()) and path.is_file() and file_id(path) == sha,
            "An artifact changed since inspection. Preserve it and run a new review. " + name,
        )
    queue = read(root / "queue.json")
    guide = read(root / "report.json")
    check(
        guide.get("draft")
        and not queue.get("ready_for_panel_trial")
        and queue["approval_state"] == "BLOCKED",
        "Only unapproved line drafts can use this local package",
    )
    selection = [
        "Draft.blend",
        "review.html",
        "guide-index.csv",
        "junctions.csv",
        "held/photo-checks.csv",
        "held/outliers.jpg",
    ]
    files = {k: (root / k).read_bytes() for k in selection if k in items}
    check(
        all(hashlib.sha256(data).hexdigest() == items[k] for k, data in files.items()),
        "Artifact changed while reading",
    )
    info = queue["brief"]
    title = "3D 설계선 검토 " + queue["review_id"]
    notes = [
        title,
        "",
        "초안 검토 전용 · 면 생성 잠금",
        "review.html에서 먼저 사진과 가이드를 비교한 뒤 Draft.blend에서 해당 선을 확인한다.",
        "사진이 포함된 로컬 자료다. 외부 공유 전 사용 범위를 확인한다.",
        "",
        f"상태 {queue['status']} · 3D 선 {info['lines']}개 · 추가 검토 항목 {len(queue['issues'])}건",
        "측정 결과는 각 검사 범위에만 적용된다. 설계선의 접점 오차와 실제 차량에 대한 오차는 별개다.",
    ]
    if "peak_px" in info:
        notes.append(f"사진 대조 {info['held']}개 · 최대 {info['peak_px']} px")
    if "subd_mm" in info:
        notes.append(f"저장된 선과 임시 섭디 경계의 최대 차이 {info['subd_mm']} mm")
    notes += ["", "우선 검토"] + [f"- {code} · {count}곳 · {name}" for code, count, name in info["next"]]
    files["READ-ME.txt"] = ("\n".join(notes) + "\n").encode("utf-8-sig")
    files["SHA256SUMS.txt"] = "".join(
        hashlib.sha256(raw).hexdigest() + "  " + name + "\n" for name, raw in files.items()
    ).encode()
    package = dest / "Line-review.zip"
    with ZipFile(package, "x", compression=ZIP_DEFLATED, compresslevel=3) as z:
        for key, raw in files.items():
            z.writestr(key, raw)
    with ZipFile(package) as z:
        check(
            z.testzip() is None and all(z.read(k) == v for k, v in files.items()), "Archive check failed"
        )
    issues = list(queue["issues"])
    flag(
        issues,
        "LOCAL_REVIEW_ONLY",
        "vehicle",
        "Review locally. No approval, transmission or surface authorization.",
        "REVIEW",
    )
    report = dict(
        status=queue["status"],
        review_id=queue["review_id"],
        issues=issues,
        approval_state="BLOCKED",
        ready_for_panel_trial=False,
        scope="Local review archive containing source photographs",
        sha256=file_id(package),
        files=list(files),
        brief=dict(package=package.name, curves=info["lines"], findings=len(queue["issues"])),
    )
    write(dest / "report.json", report)
    return report
