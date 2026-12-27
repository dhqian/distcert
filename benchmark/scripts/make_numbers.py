"""Print the numbers quoted in the text of the paper, computed from data/exact.json.gz, data/lower.json.gz and
data/upper.json.gz (the same data as the figures), with data/duality_detection.json added to the curves of
Distcert's upper and lower modes (see add_duality_detection).

    python scripts/make_numbers.py
"""
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
GROUPS = "ABCDE"
INF = float("inf")


def load(name):
    with gzip.open(HERE / "data" / name, "rt") as f:
        return json.load(f)


def add_duality_detection(ex, lo, up):
    """Add to the curves of Distcert's upper and lower modes the time these modes spend, before their search, on
    finding and verifying an exchange of the two sectors (data/duality_detection.json, measured per instance on the
    benchmark machine). The modes were run on each sector separately, and these curves combine the two runs (or take
    sector X alone when the exchange exists); the exact mode does this step inside its timed search."""
    det = json.loads((HERE / "data" / "duality_detection.json").read_text())

    def shifted(recs, budget):
        return {i: [[round(t + det[i], 4), b] for t, b in tr if t + det[i] <= budget] for i, tr in recs.items()}

    up["short"]["distcert"] = shifted(up["short"]["distcert"], 100.0)
    lo["short"]["distcert"] = shifted(lo["short"]["distcert"], 100.0)
    lo["long"]["distcert"] = shifted(lo["long"]["distcert"], 1000.0)
    for tag in ex["separate"]:
        ex["separate"][tag] = shifted(ex["separate"][tag], 100.0)


def at(trace, t, kind, scale=1.0):
    """Bound of a trace at time t (lower bounds start at 0, upper bounds at infinity)."""
    vals = [b for s, b in trace if s * scale <= t]
    if kind == "L":
        return max(vals, default=0)
    return min(vals, default=INF)


def reach(trace, ref, kind):
    """First time at which the bound reaches ref (None if never)."""
    for s, b in sorted(trace):
        if (b >= ref if kind == "L" else b <= ref):
            return s
    return None


def proved(lo, up, scale=1.0):
    """First time at which the lower bound meets the upper bound (None if never)."""
    for t in sorted({s * scale for s, _ in lo} | {s * scale for s, _ in up}):
        if at(lo, t, "L", scale) >= at(up, t, "U", scale):
            return t
    return None


def count(times, t):
    return sum(1 for x in times if x is not None and x <= t)


def median_time(times):
    m = float(np.median([INF if x is None else x for x in times]))
    return ">100" if m > 100 else f"{m:.3g}"


def main():
    ex, lo, up = load("exact.json.gz"), load("lower.json.gz"), load("upper.json.gz")
    add_duality_detection(ex, lo, up)
    meta = ex["instances"]
    names = sorted(meta)
    ref = {i: meta[i][1] for i in names}
    group = {i: meta[i][0] for i in names}
    by_group = {g: [i for i in names if group[i] == g] for g in GROUPS}
    print(f"instances {len(names)}; per group", {g: len(v) for g, v in by_group.items()})

    print("\n== Upper bounds (Table 2): median time to U = d_ref")
    for tag, recs in up["short"].items():
        times = {i: reach(recs[i], ref[i], "U") for i in names}
        row = [median_time([times[i] for i in by_group[g]]) for g in GROUPS]
        print(f"  {tag:12s}", row, " reached within 0.1/1/100 s:",
              [count(times.values(), t) for t in (0.1, 1, 100)])

    print("\n== Lower bounds (Table 3)")
    lower_times = {}
    for tag, recs in lo["short"].items():
        times = {i: reach(recs[i], ref[i], "L") for i in names}
        lower_times[tag] = times
        means = [np.mean([at(recs[i], t, "L") / ref[i] for i in names]) for t in (0.1, 1, 10, 100)]
        print(f"  {tag:18s} L=d_ref within 0.1/1/10/100 s:", [count(times.values(), t) for t in (0.1, 1, 10, 100)],
              " mean L/d_ref:", [f"{m:.3f}" for m in means])
    a, b = lo["short"]["distcert"], lo["short"]["distqldpc-cc"]
    for t in (0.1, 1, 10, 100):
        hi = sum(at(a[i], t, "L") > at(b[i], t, "L") for i in names)
        eq = sum(at(a[i], t, "L") == at(b[i], t, "L") for i in names)
        print(f"  Distcert vs DistQLDPC (CC) at {t:g} s: higher {hi}, equal {eq}, lower {len(names) - hi - eq}")
    e = by_group["E"]
    print("  group E: L=d_ref within 100 s", count([lower_times["distcert"][i] for i in e], 100), "of", len(e),
          " mean L/d_ref", f"{np.mean([at(a[i], 100, 'L') / ref[i] for i in e]):.3f}")
    print("  1000-s runs (groups D and E, one instance per code):")
    for tag, recs in lo["long"].items():
        ns = sorted(recs)
        print(f"    {tag:18s} L=d_ref {count([reach(recs[i], ref[i], 'L') for i in ns], 1000)} of {len(ns)},"
              f" mean L/d_ref after 1000 s {np.mean([at(recs[i], 1000, 'L') / ref[i] for i in ns]):.3f}")

    print("\n== Exact distances (Table 4)")
    proof = {}
    for tag, recs in ex["short"].items():
        proof[tag] = {i: proved(recs[i]["L"], recs[i]["U"]) for i in names}
        print(f"  {tag:18s} proved within 0.1/1/10/100 s:", [count(proof[tag].values(), t) for t in (0.1, 1, 10, 100)],
              " per group:", [count([proof[tag][i] for i in by_group[g]], 100) for g in GROUPS])
    ours, cc = proof["distcert"], proof["distqldpc-cc"]
    others = [i for i in names if any(proof[t][i] is not None for t in proof if t != "distcert")]
    print("  proved by another tool but not by Distcert:", [i for i in others if ours[i] is None])
    both = [i for i in names if ours[i] is not None and cc[i] is not None]
    print(f"  proved by both Distcert and DistQLDPC (CC): {len(both)}, Distcert first on "
          f"{sum(ours[i] < cc[i] for i in both)}")
    for g in "ABC":
        print(f"  median search time of distances proved by Distcert, group {g}:",
              f"{np.median([ours[i] for i in by_group[g] if ours[i] is not None]):.2g} s")
    print("  1000-s runs:")
    for tag, recs in ex["long"].items():
        ns = sorted(recs)
        times = [proved(recs[i]["L"], recs[i]["U"]) for i in ns]
        print(f"    {tag:18s} proved {count(times, 1000)} (within 100 s: {count(times, 100)}) of {len(ns)},"
              f" mean L/d_ref after 1000 s {np.mean([at(recs[i]['L'], 1000, 'L') / ref[i] for i in ns]):.3f}")
    for tag in ("distcert", "distqldpc-cc"):
        recs = ex["short"][tag]
        times = [reach(recs[i]["U"], ref[i], "U") for i in names]
        print(f"  exact-mode upper bound of {tag} reaches d_ref within 0.01/0.1/1/100 s:",
              [count(times, t) for t in (0.01, 0.1, 1, 100)])
    recs = ex["short"]["distcert"]
    missed = [i for i in names if reach(recs[i]["U"], ref[i], "U") is None]
    print(f"  exact mode, upper bound not at d_ref after 100 s: {len(missed)} instances, groups",
          sorted({group[i] for i in missed}))
    for i in missed:
        if i.startswith("bb_n2592_k8"):
            print(f"    {i}: d_ref {ref[i]}, final U {at(recs[i]['U'], 100, 'U')}")

    print("\n== Joint and separate searches")
    sep = ex["separate"]
    for scale, label in ((2.0, "taking turns (times doubled)"), (1.0, "a core each")):
        times = {i: proved(sep["lower_bound"][i], sep["upper_bound"][i], scale) for i in names}
        print(f"  separate modes, {label}: proved within 0.1/1/10/100 s:",
              [count(times.values(), t) for t in (0.1, 1, 10, 100)])
        only_joint = [i for i in names if ours[i] is not None and (times[i] is None or times[i] > 100)]
        only_sep = [i for i in names if times[i] is not None and times[i] <= 100 and ours[i] is None]
        print(f"    proved by the exact mode only: {len(only_joint)}; by the separate modes only: {len(only_sep)}",
              sorted(only_sep))

    print("\n== Logical operators lighter than d_ref found in these runs (should be none)")
    for kind, data in (("exact", ex["short"]), ("long", ex["long"])):
        for tag, recs in data.items():
            low = [i for i in recs if at(recs[i]["U"], INF, "U") < ref[i]]
            if low:
                print(f"  {kind} {tag}:", low)
    for tag, recs in up["short"].items():
        low = [i for i in names if at(recs[i], INF, "U") < ref[i]]
        if low:
            print(f"  upper {tag}:", low)
    low = [i for i in names if at(sep["upper_bound"][i], INF, "U") < ref[i]]
    if low:
        print("  separate upper mode:", low)


if __name__ == "__main__":
    main()
