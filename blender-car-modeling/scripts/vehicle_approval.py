"""Version-bound user decision at the lines-only checkpoint. Never creates a user decision."""

from pathlib import Path
import re
from quality import check, read, write, flag, file_id, result
from vehicle_plan import ADDED, CATALOG, fingerprint

GATED = {"loft", "shell", "cage", "seams", "align", "place", "bodyfit", "cut", "dress"}


def verify_estimate(path, report):
    """The user may accept disclosed unknowns. Defects and later edits still stop the build."""
    check(
        report.get("schema") == 1
        and report.get("basis") == "estimated"
        and report.get("approval_state") == "AWAITING_ESTIMATE"
        and not any(i["severity"] == "FAIL" for i in report["issues"]),
        "The estimated line review still has defects to fix",
    )
    check(set(CATALOG) - ADDED <= report["groups"].keys() and report.get("bindings"), "Missing line groups")
    body = {k: v for k, v in report.items() if k not in ("review_id", "review_sha256", "question")}
    check(fingerprint(body)[:16] == report.get("review_id"), "Line report changed")
    check(fingerprint(report["disclosed"])[:16] == report["disclosed_id"], "Disclosure changed")
    check(report["review_sha256"] == file_id(path.parent / "review.html"), "The presented review changed")
    check(report["line_scene"] in report["inputs"], "Line source missing")
    for name, digest in report["inputs"].items():
        check(
            file_id(name) == digest,
            "New line, photo check or plan revision. Recheck and request fresh confirmation.",
        )
    return report


def verify_checkpoint(path):
    report = read(path)
    if report.get("scope") == "Estimated vehicle guide checkpoint":
        return verify_estimate(path, report)
    check(
        report.get("scope") == "Vehicle guide checkpoint" and report.get("schema") == 1,
        "Select a lines/report.json",
    )
    check(
        report.get("status") == "PASS"
        and not report.get("issues")
        and report.get("approval_state") == "AWAITING_USER",
        "The line survey still has unresolved measurements",
    )
    check(
        set(CATALOG) - ADDED <= report["groups"].keys()
        and report.get("verified_rails")
        and report.get("bindings"),
        "Missing line groups or curve bindings",
    )
    body = {k: v for k, v in report.items() if k not in ("review_id", "review_sha256")}
    check(fingerprint(body)[:16] == report.get("review_id"), "Line report changed")
    check(report["review_sha256"] == file_id(path.parent / "review.html"), "The presented review changed")
    check(
        report.get("line_scene") in report["inputs"] and report.get("manifest") in report["inputs"],
        "Line source missing",
    )
    for name, digest in report["inputs"].items():
        check(
            file_id(name) == digest,
            "New line, camera, plan or reference revision. Recheck and request fresh confirmation.",
        )
    return report


# Anything that refuses, asks, postpones or changes the lines. One hit is enough to ask again.
HOLD = (
    r"[?\uff1f]|지\s*(?:마|말)|말아|말고|마라|안\s*(?:해|돼|되|할|만들)|않|못\s*(?:하|해|만들)|아니|아냐|싫|별로|미승인|불승인"
    r"|잠깐|잠시|기다|보류|취소|멈|나중|아직|이전|예전|전에|고치|고쳐|수정|바꾸|바꿔|다시|빼고|제외|대신|이상해|틀렸|틀려"
    r"|근데|그런데|하지만|다만|(?:은|는|한|인|던)데|왜|어떻|무슨|얼마|언제|까요|문구|준비|확인"
    r"|\b(?:no|not|don'?t|stop|wait|but|except|later|change|fix)\b"
)
AGREE = (
    r"^\s*(?:응|웅|넵|네|예|어|그래|그럼|ㅇ)(?=[\s.,!~]|ㅇ|ㅋ|$)|당연|물론|좋아|좋다|좋네|오케이|오키|콜|ㄱㄱ|고고|가자|가즈아"
    r"|진행|승인|확정|만들어|만드(?:쇼|세|시|셔|십|삼)|해\s*(?:줘|봐|라|주|도)|하(?:자|쇼|셔|세요|십시오|삼)|마음대로|맘대로"
    r"|\b(?:yes|yeah|sure|ok|okay|go|approved?)\b"
)


def agrees(asked, text):
    """An affirmative tone counts, but only as the direct answer to the approval question."""
    asked = asked if isinstance(asked, str) else ""
    return bool(
        re.search(r"까요\s*[?\uff1f]|\?\s*$", asked.strip())
        and len(text) <= 60
        and re.search(AGREE, text, re.I)
        and not re.search(HOLD, text, re.I)
    )


def decision(note, report):
    estimated = report.get("basis") == "estimated"
    check(
        note.get("origin") == "user_chat"
        and note.get("decision") == ("approve_estimates" if estimated else "approve")
        and note.get("review_id") == report["review_id"],
        "Need the user's explicit decision on this exact review",
    )
    if estimated:
        check(
            note.get("disclosed_id") == report["disclosed_id"],
            "Show the listed estimates to the user first, then record the disclosed_id they answered",
        )
    text = note.get("actual_reply", "").strip()
    check(text and len(text) < 4000, "An exact affirmative user reply is required")
    revision = re.escape(report["review_id"])
    words = re.sub(r"[\s.,!~。]+", "", text).casefold()
    # Require a whole affirmative phrase. A substring of a negation, quote, earlier
    # decision, question, amendment or the label of a button cannot grant consent.
    polite = r"(?:해줘요?|해주세요|해주라|해라|해요?|한다|합니다|합시다|할게요?|하자|함)"
    approval = r"(?:(?:승인|컨펌|확정)" + polite + r"?)"
    ahead = r"(?:이대로|그대로|이걸로|이상태로|이버전으로|이어서|계속|다음)"
    target = r"(?:차체)?(?:면작업|면생성|면|모델링|다음단계로|다음단계|다음으로|섭디)?(?:을|를|도)?"
    go = (
        r"(?:진행(?:시켜(?:줘|주세요)?|" + polite + r")?|넘어가(?:줘|자)?|시작(?:" + polite + r")?|가자"
        r"|ㄱ+|고고+)"
    )
    proceed = r"(?:" + ahead + r"?" + target + go + r")"
    # "Make it" alone may repeat the original request, so it needs a word that answers the review.
    build = r"(?:만들어(?:줘요?|봐|주세요|보자)|해(?:줘요?|봐|보자|주세요))"
    short = r"(?:네|예|넵|응|웅|어|그래|좋아|좋다|오케이|오키|ㅇㅇ|ㅇㅋ|ok|okay)"
    accept = (
        r"(?:추정|미확정)(?:부분|부위|구간|항목)?(?:은|는|도|을|를)?"
        r"(?:다|모두|전부)?(?:포함|허용|인정|감안)(?:해서|하고|하여|한채로|한상태로)?"
    )
    patterns = [
        r"(?:yes|goahead|proceed|approved?|confirmed|yesproceed|looksgoodproceed|ok|okay)",
        short,
        short + r"?(?:3d선|선|라인|가이드)?" + approval + r"(?:" + proceed + r")?",
        short + r"?" + proceed,
        r"해(?:봐|보자)",
        short + r"(?:" + ahead + r"|(?:차체)?면)?(?:을|를|도)?" + build,
        r"(?:" + ahead + r"(?:차체)?면?|(?:차체)?면)(?:을|를|도)?" + build,
        r"3d선검토" + revision + r"승인(?:이버전으로차체면작업을진행해줘)?",
    ]
    if estimated:
        patterns += [
            short + r"?" + accept + r"(?:" + approval + r"|" + proceed + r"|(?:(?:차체)?면(?:을|를|도)?)?" + build + r"|" + polite + r")",
            r"3d선검토" + revision + r"추정포함승인(?:이버전으로차체면작업을진행해줘)?",
        ]
    check(
        any(re.fullmatch(p, words, re.I) for p in patterns) or agrees(note.get("asked"), text),
        "The reply does not unambiguously confirm this revision. Never manufacture approval.",
    )


def confirm(src, dst):
    note = read(src)
    issues = []
    try:
        path = (src.parent / note["report"]).resolve(strict=True)
        report = verify_checkpoint(path)
        decision(note, report)
        record = dict(
            scope="Confirmed 3D lines",
            review_id=report["review_id"],
            report=str(path),
            report_sha256=file_id(path),
            decision=str(src.resolve()),
            decision_sha256=file_id(src),
            line_scene=report["line_scene"],
            basis=report.get("basis", "measured"),
        )
        write(dst / "approval.json", record)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        flag(
            issues,
            "USER_CONFIRMATION_REQUIRED",
            "lines",
            "Resolve outstanding checks or wait for an explicit user decision after the review.",
            "REVIEW",
            reason=str(exc),
        )
    out = dict(
        status=result(issues),
        basis=None if issues else record["basis"],
        scope="Line decision only. Cutting needs separate shape checks.",
        issues=issues,
        ready_for_panel_trial=not issues,
    )
    write(dst / "report.json", out)
    return out


def fixture(spec, operation):
    # Only the exact, bundled non-vehicle workshop examples. Marking a car "synthetic"
    # or "fixture" must never be sufficient to make unrelated tasks skip the checkpoint.
    examples = {"align": ["align"], "place": ["place"], "loft": ["loft"], "cut": ["cut", "compound"]}
    for key in examples.get(operation, []):
        base = read(Path(__file__).resolve().parents[1] / "references" / (key + ".json"))
        if spec == base or (key == "place" and spec == dict(base, max_move_mm=0.1)):
            return True
    return False


def authority(src, operation, blend=None, controls=None):
    spec = read(src)
    if operation not in GATED or fixture(spec, operation):
        return None
    check("line_approval" in spec, "No user confirmation for the vehicle's full 3D line survey")
    receipt = read(src.parent / spec["line_approval"])
    check(receipt.get("scope") == "Confirmed 3D lines", "Invalid checkpoint")
    path = Path(receipt["report"])
    note = Path(receipt["decision"])
    check(
        file_id(path) == receipt["report_sha256"] and file_id(note) == receipt["decision_sha256"],
        "Review or decision changed",
    )
    report = verify_checkpoint(path)
    decision(read(note), report)
    check(report["review_id"] == receipt["review_id"], "Wrong review version")
    check(report["line_scene"] == receipt["line_scene"], "Wrong approved guide file")
    if operation == "loft":
        estimated = report.get("basis") == "estimated"
        check(
            blend and (controls or estimated),
            "Use the approved guide scene and --controls to build a vehicle patch",
        )
        if not estimated:
            check(
                file_id(controls) == report["inputs"][report["manifest"]],
                "The control manifest is not approved",
            )
        mapped = {g.get("curve") for g in spec["guides"]}
        check(
            mapped and mapped <= set(report["bindings"]),
            "Build each patch from its actual reviewed spatial curves",
        )
        if any(report["bindings"][k]["role"] == "throat" for k in mapped):
            raise ValueError("An inset guide belongs to the later return surface, not the outer shell")
    return report


def blocked(src, operation, blend=None, controls=None):
    try:
        authority(src, operation, blend, controls)
        return None
    except (ValueError, KeyError, TypeError, OSError) as exc:
        issues = []
        flag(
            issues,
            "LINES_OR_APPROVAL_REQUIRED",
            operation,
            "Complete the guide survey, show the user the review and wait for their explicit confirmation of that revision.",
            "REVIEW",
            reason=str(exc),
        )
        return dict(
            status="REVIEW",
            issues=issues,
            scope="Stopped before vehicle surfacing",
            ready_for_panel_trial=False,
            trial=None,
        )


def native_guard(src, out, operation, controls=None):
    """Repeat the guard on the Blender side, including direct background entry points."""
    import bpy

    src = Path(src).resolve()
    scene = bpy.context.scene
    reason = blocked(src, operation, bpy.data.filepath, controls)
    if reason:
        write(out, reason)
        return False
    report = authority(src, operation, bpy.data.filepath, controls)
    if report is None:
        if operation == "loft":
            check(not bpy.data.filepath, "Run the isolated analytic patch in a fresh scene only")
        else:
            cfg = read(src)
            name = cfg.get("object", cfg.get("master"))
            obj = scene.objects.get(name) if name else None
            check(
                obj and max(obj.dimensions) * scene.unit_settings.scale_length < 2.0,
                "Expected the small isolated workshop fixture",
            )
        return True
    issues = []
    # A derivative must retain the exact measured curves and camera poses, even when the
    # existing master has changed. Approval does not transfer to a different vehicle.
    from qa_native import verify

    estimated = report.get("basis") == "estimated"
    try:
        if file_id(bpy.data.filepath) != report["inputs"][report["line_scene"]]:
            check(
                scene.get("approved_line_revision") == report["review_id"],
                "The derivative has no approved line lineage",
            )
        if not estimated:
            verify_dict = read(report["manifest"])
            check(
                verify(verify_dict)["status"] == "PASS", "Registered guide or camera changed in this scene"
            )
        from line_export import snapshot

        measured = snapshot(None if estimated else Path(report["manifest"]))
        traced = {k: pts for k, pts in measured["curves"].items() if k in report["bindings"]}
        check(
            fingerprint(traced) == report["curve_revision"],
            "A bound 3D guide changed. Reconfirm the new version.",
        )
    except Exception as exc:
        flag(
            issues,
            "SCENE_REVISION",
            operation,
            "Go back to the inspected guide snapshot, then recheck any changed curve or camera.",
            "REVIEW",
            reason=str(exc),
        )
    if issues:
        write(
            out,
            dict(
                status="REVIEW",
                scope="Unconfirmed revision",
                issues=issues,
                trial=None,
                ready_for_panel_trial=False,
            ),
        )
        return False
    scene["approved_line_revision"] = report["review_id"]
    # Travels with every derivative file, so an estimated body is never handed over as measured.
    scene["guide_basis"] = report.get("basis", "measured")
    return True
