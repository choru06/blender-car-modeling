"""Compare the same ordered contour marks. No camera fit, sensor read, or choice of control."""
import numpy as np

from quality import check


def residuals(row):
    """Signed projected minus observed coordinate per 1000 px. Null is a miss."""
    values = [None] * len(row["ok"])
    scale = 1000.0 / row["cam"].size[0]
    for i, err in zip(np.flatnonzero(row["ok"]), row["err"]):
        values[i] = round(float(err * scale), 5)
    return values


def compare(previous, current, row):
    """Find losses even if the two runs have equal coverage counts or a better P95."""
    check(len(previous) == len(current) == len(row["ok"]), "Contour samples changed. Start a new comparison.")
    lost, gained, common = [], [], []
    for i, (a, b) in enumerate(zip(previous, current)):
        if a is not None:
            check(type(a) in (float, int) and np.isfinite(a), "Invalid saved profile error")
        if b is None:
            if a is not None:
                lost.append(i)
        elif a is None:
            gained.append(i)
        else:
            common.append(i)
    diff = dict(paired=len(common), lost=lost, gained=gained)
    if common:
        # Check all samples, including outliers that were already above budget.
        index = max(common, key=lambda i: abs(current[i]) - abs(previous[i]))
        jump = abs(current[index]) - abs(previous[index])
        budget = row["info"].get("budget", 0)
        crossed = [i for i in common if budget and abs(previous[i]) <= budget < abs(current[i])]
        if crossed:
            diff["crossed"] = crossed
            if jump <= max(1.0, 0.25 * budget):
                index = max(crossed, key=lambda i: abs(current[i]) - abs(previous[i]))
                jump = abs(current[index]) - abs(previous[index])
        if jump > max(1.0, 0.25 * budget) or crossed:
            k = int(row["ok"][:index].sum())
            axis = ("left", "right") if row["j"] == 0 else ("up", "down")
            diff["local"] = dict(
                index=index,
                before=previous[index],
                after=current[index],
                increase=round(jump, 5),
                target=row["marks"][index].tolist(),
                seen=row["hit"][index].round(2).tolist(),
                sense=axis[int(current[index] < 0)],
                near_mm=row["xyz"][k].round(1).tolist(),
                support_edge=row["ends"][k].tolist(),
            )
    if lost:
        diff["lost_target"] = row["marks"][lost[0]].tolist()
    return diff


def warning(diff):
    """Name the lost observation first. Only measured samples have a supporting edge."""
    if diff.get("lost"):
        return dict(index=diff["lost"][0], target=diff["lost_target"], lost=len(diff["lost"]))
    return diff.get("local", {})
