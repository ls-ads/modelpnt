"""Per-item screens against the worst of repeated serial controls."""
import math
from statistics import median


def regressions(scores, controls, rules):
    """Each rule specifies direction (+1 higher / -1 lower) and absolute margin."""
    if len(controls) < 2 or not rules:
        raise ValueError("need repeat controls and quality criteria")
    failures = []
    for name, (direction, margin) in rules.items():
        if direction not in (-1, 1) or not math.isfinite(margin) or margin < 0:
            raise ValueError("invalid quality rule")
        samples = [direction * row[name] for row in [scores, *controls]]
        if not all(map(math.isfinite, samples)):
            raise ValueError("nonfinite quality")
        if samples[0] + margin < min(samples[1:]):
            failures.append(name)
    return failures


def rates(cell, flags):
    rows = cell["records"]
    count = len(rows)*cell["width"]
    times = [r["received"]-r["sent"] for r in rows]
    if (not count or len(flags) != count or not math.isfinite(cell["seconds"])
            or cell["seconds"] <= 0 or not all(math.isfinite(t) and t > 0 for t in times)):
        raise ValueError("incomplete throughput measurement")
    depth = cell["depth"]
    if not 1 <= depth <= len(rows) or rows[-1]["received"] != cell["seconds"]:
        raise ValueError("invalid cell bounds")
    for i, record in enumerate(rows):
        if (record["offset"] != i*cell["width"] or record["sent"] < 0
                or (i and (rows[i-1]["sent"] > record["sent"]
                           or rows[i-1]["received"] > record["received"]))
                or (i >= depth and record["sent"] < rows[i-depth]["received"])
                or (i < depth and record["sent"] >= rows[0]["received"])):
            raise ValueError("inconsistent queue timing")
    rate = 60 / cell["seconds"]
    return dict(outputs=count, flagged=sum(map(bool, flags)), per_min=count*rate,
                passing_per_min=sum(not f for f in flags)*rate,
                median_job_s=median(times), max_job_s=max(times))
