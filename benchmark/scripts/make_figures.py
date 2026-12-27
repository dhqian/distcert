"""Draw Figs. 2-6 of the paper (in the order of the results: upper, lower, exact) from data/exact.json.gz, data/lower.json.gz and data/upper.json.gz.

    python scripts/make_figures.py            (writes figures/fig2.pdf ... figures/fig6.pdf)

Each data file maps instances ("<code>__i<relabeling>") to [group, d_ref] and holds, per tool, whole-code bound
curves: lists of [seconds, bound] at the times the bound improved (one core; tools that work on one sector at a
time were combined as if the two sectors shared the core in alternation). The time that Distcert's upper and lower
modes spend on detecting an exchange of the two sectors (data/duality_detection.json) is added to their curves.
"""
import gzip
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
DATA, OUT = HERE / "data", HERE / "figures"
INK, MUTED, GRID = "#1b2938", "#52606f", "#dce1e5"
GROUPS = [("A", r"$d\leq 16$"), ("B", r"$17\leq d\leq 20$"), ("C", r"$21\leq d\leq 24$"),
          ("D", r"$25\leq d\leq 32$"), ("E", r"$d\geq 33$")]
BLUE = "#216fcb"
PROVERS = [("distcert", "Distcert", BLUE),
           ("distqldpc-cc", "DistQLDPC (CC)", "#de5a22"),
           ("qedist", "QEDist", "#0b9576"),
           ("tropidist", "tropidist", "#cb8b00"),
           ("m4ri-cc", "dist-m4ri (CC)", "#d76492"),
           ("distqldpc-maxsat", "DistQLDPC (MaxSAT)", "#407521")]
UPPERS = [("distcert", "Distcert", BLUE),
          ("stern", "Stern", "#eb6834"),
          ("m4ri-rw", "dist-m4ri (RW)", "#1baf7a"),
          ("sqetch", "sQetch", "#eda100"),
          ("qdistevol", "QDistEvol", "#e87ba4"),
          ("qdistrnd", "QDistRnd", "#008300"),
          ("bposd", "BP-OSD", "#6250d6")]
TICKS = [.01, .1, 1, 10, 100]
LONG_TICKS = [.01, .1, 1, 10, 100, 1000]
TIME = r"time $t$ on one core (s)"
# Arial, or Liberation Sans (metrically identical to Arial) where Arial is not installed, also for the math; the
# TikZ figures use Helvetica. At the printed width (\textwidth = 6.3 in for figsize 6.6 in) labels come out at
# about 8 pt and ticks at 7 pt.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
                     "mathtext.bf": "sans:bold", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
                     "font.size": 8.6, "pdf.fonttype": 42, "axes.titlesize": 8.6, "legend.fontsize": 7.9})


def load(name):
    with gzip.open(DATA / name, "rt") as f:
        return json.load(f)


def add_duality_detection(ex, lo, up):
    """Add to the curves of Distcert's upper and lower modes the time these modes spend, before their search, on
    finding and verifying an exchange of the two sectors (data/duality_detection.json, measured per instance on the
    benchmark machine). The modes were run on each sector separately, and these curves combine the two runs (or take
    sector X alone when the exchange exists); the exact mode does this step inside its timed search."""
    det = json.loads((DATA / "duality_detection.json").read_text())

    def shifted(recs, budget):
        return {i: [[round(t + det[i], 4), b] for t, b in tr if t + det[i] <= budget] for i, tr in recs.items()}

    up["short"]["distcert"] = shifted(up["short"]["distcert"], 100.0)
    lo["short"]["distcert"] = shifted(lo["short"]["distcert"], 100.0)
    lo["long"]["distcert"] = shifted(lo["long"]["distcert"], 1000.0)
    for tag in ex["separate"]:
        ex["separate"][tag] = shifted(ex["separate"][tag], 100.0)


def style(ax, ticks=TICKS):
    ax.set_xscale("log")
    ax.set_xlim(ticks[0], ticks[-1])
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.tick_params(colors=MUTED, labelsize=7.6, length=0, pad=3)
    ax.set_axisbelow(True)
    ax.grid(True, color=GRID, lw=.6)
    for spine in ax.spines.values():
        spine.set_visible(False)


def width(i):
    return dict(linewidth=1.9 if i == 0 else 1.15, zorder=6 if i == 0 else 3)


def panel(ax, label, text=""):
    ax.set_title(f"({label})  {text}".rstrip(), color=INK, loc="left", pad=4)


def step_statistic(traces, refs, start, ticks=TICKS, scale=1.0, statistic=np.median):
    """Statistic over instances of bound / d_ref as a step function of time (times multiplied by `scale`)."""
    changes = sorted((t * scale, j, b / ref) for j, (trace, ref) in enumerate(zip(traces, refs)) for t, b in trace)
    states = np.full(len(traces), start, dtype=float)
    x, y = [ticks[0]], [float(statistic(states))]
    for i, (t, j, v) in enumerate(changes):
        states[j] = v
        if i + 1 < len(changes) and changes[i + 1][0] == t:
            continue
        m = float(statistic(states))
        if t <= ticks[0]:
            y[0] = m
        elif t <= ticks[-1] and m != y[-1]:
            x.append(t)
            y.append(m)
    return x + [ticks[-1]], y + [y[-1]]


def exact_time(rec):
    """First time at which the tool's own lower bound met its own upper bound (None if never)."""
    for t in sorted({t for t, _ in rec["L"]} | {t for t, _ in rec["U"]}):
        lo = max([b for s, b in rec["L"] if s <= t], default=0)
        up = min([w for s, w in rec["U"] if s <= t], default=np.inf)
        if lo >= up:
            return t
    return None


def cumulative(ax, times, ticks, color, i):
    hits = sorted(t for t in times if t is not None)
    x, y = [ticks[0]], [sum(1 for t in hits if t <= ticks[0])]
    for k, t in enumerate(hits):
        if ticks[0] < t <= ticks[-1]:
            x.append(t)
            y.append(k + 1)
    ax.step(x + [ticks[-1]], y + [y[-1]], where="post", color=color, **width(i))


def two_panels(tools):
    """Two panels side by side, with the legend of `tools` above them (outside the axes, so it covers no data)."""
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0))
    fig.subplots_adjust(left=.08, right=.975, top=.77, bottom=.15, wspace=.24)
    fig.legend(handles=handles(tools), loc="upper center", bbox_to_anchor=(.53, 1.0), ncol=3, frameon=False,
               labelcolor=INK, handlelength=2.0, columnspacing=2.2)
    return fig, axes


def group_panels():
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.2))
    fig.subplots_adjust(left=.08, right=.985, top=.94, bottom=.1, wspace=.27, hspace=.44)
    return fig, axes.ravel()


def legend(ax, handles, **kw):
    ax.legend(handles=handles, frameon=False, labelcolor=INK, handlelength=2.0, **kw)


def handles(tools):
    return [Line2D([], [], color=c, label=n, **width(i)) for i, (_, n, c) in enumerate(tools)]


def fig_exact(ex):
    """Distances proved over time."""
    fig, axes = two_panels(PROVERS)
    for ax, label, rnd, ticks, text in ((axes[0], "a", "short", TICKS, "507 instances, 100 s"),
                                        (axes[1], "b", "long", LONG_TICKS, "57 codes of groups D and E, 1000 s")):
        style(ax, ticks)
        panel(ax, label, text)
        for i, (tag, _, color) in enumerate(PROVERS):
            if tag in ex[rnd]:
                cumulative(ax, [exact_time(r) for r in ex[rnd][tag].values()], ticks, color, i)
        ax.set_xlabel(TIME, color=MUTED)
    axes[0].set_ylabel("distances proved", color=MUTED)
    axes[0].set_ylim(0, 320)
    axes[1].set_ylim(0, 15)
    fig.savefig(OUT / "fig5.pdf")
    plt.close(fig)


def fig_joint(ex):
    """Exact mode against the separate upper and lower modes sharing one core."""
    meta, exact, sep = ex["instances"], ex["short"]["distcert"], ex["separate"]
    fig, axes = group_panels()
    for ax, label, (g, text) in zip(axes, "abcde", GROUPS):
        style(ax)
        panel(ax, label, f"group {g}, {text}")
        names = [i for i in meta if meta[i][0] == g]
        refs = [meta[i][1] for i in names]
        ax.set_ylim(0, 2)
        ax.axhline(1, color=MUTED, lw=.7, zorder=2)
        for kind, start in (("L", 0.), ("U", np.inf)):
            x, y = step_statistic([exact[i][kind] for i in names], refs, start)
            ax.step(x, np.minimum(y, 3), where="post", color=BLUE, **width(0))
        for tag, start in (("lower_bound", 0.), ("upper_bound", np.inf)):
            x, y = step_statistic([sep[tag][i] for i in names], refs, start, scale=2.0)
            ax.step(x, np.minimum(y, 3), where="post", color=MUTED, linestyle=(0, (3, 1.5)), linewidth=1.2, zorder=4)
    axes[-1].set_axis_off()
    legend(axes[-1], [Line2D([], [], color=BLUE, label="exact mode", **width(0)),
                      Line2D([], [], color=MUTED, linestyle=(0, (3, 1.5)), linewidth=1.2,
                             label="upper and lower modes,\ntimes doubled")], loc="center left")
    fig.text(.5, .015, TIME, color=MUTED, ha="center")
    fig.text(.012, .52, r"median $L/d_{\mathrm{ref}}$ and $U/d_{\mathrm{ref}}$", color=MUTED, rotation=90,
             va="center")
    fig.savefig(OUT / "fig6.pdf")
    plt.close(fig)


def group_figure(data, tools, kind, name, ylim, ylabel):
    meta = data["instances"]
    fig, axes = group_panels()
    for ax, label, (g, text) in zip(axes, "abcde", GROUPS):
        style(ax)
        panel(ax, label, f"group {g}, {text}")
        names = [i for i in meta if meta[i][0] == g]
        refs = [meta[i][1] for i in names]
        ax.set_ylim(*ylim)
        ax.axhline(1, color=MUTED, lw=.7, zorder=2)
        for i, (tag, _, color) in enumerate(tools):
            x, y = step_statistic([data["short"][tag][n] for n in names], refs, 0. if kind == "L" else np.inf)
            ax.step(x, np.minimum(y, ylim[1] + 1), where="post", color=color, **width(i))
    axes[-1].set_axis_off()
    legend(axes[-1], handles(tools), loc="center left")
    fig.text(.5, .015, TIME, color=MUTED, ha="center")
    fig.text(.012, .52, ylabel, color=MUTED, rotation=90, va="center")
    fig.savefig(OUT / name)
    plt.close(fig)


def fig_lower_reached(lo):
    """Lower bounds reaching d_ref (100 s) and mean lower bound in the 1000 s runs."""
    meta = lo["instances"]
    fig, axes = two_panels(PROVERS)
    ax = axes[0]
    style(ax)
    panel(ax, "a", "507 instances, 100 s")
    for i, (tag, _, color) in enumerate(PROVERS):
        times = [next((t for t, b in tr if b >= meta[x][1]), None) for x, tr in lo["short"][tag].items()]
        cumulative(ax, times, TICKS, color, i)
    ax.set_ylim(0, 320)
    ax.set_ylabel(r"instances with $L$ = $d_{\mathrm{ref}}$", color=MUTED)
    ax.set_xlabel(TIME, color=MUTED)
    ax = axes[1]
    style(ax, LONG_TICKS)
    panel(ax, "b", "57 codes of groups D and E, 1000 s")
    for i, (tag, _, color) in enumerate(PROVERS):
        if tag in lo["long"]:
            names = sorted(lo["long"][tag])
            x, y = step_statistic([lo["long"][tag][n] for n in names], [meta[n][1] for n in names], 0., LONG_TICKS,
                                  statistic=np.mean)
            ax.step(x, y, where="post", color=color, **width(i))
    ax.set_ylim(0, 1)
    ax.set_ylabel(r"mean $L/d_{\mathrm{ref}}$", color=MUTED)
    ax.set_xlabel(TIME, color=MUTED)
    fig.savefig(OUT / "fig4.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("*.pdf"):
        old.unlink()
    ex, lo, up = load("exact.json.gz"), load("lower.json.gz"), load("upper.json.gz")
    add_duality_detection(ex, lo, up)
    group_figure(up, UPPERS, "U", "fig2.pdf", (0.95, 2.0), r"median $U/d_{\mathrm{ref}}$")
    group_figure(lo, PROVERS, "L", "fig3.pdf", (0, 1.05), r"median $L/d_{\mathrm{ref}}$")
    fig_lower_reached(lo)
    fig_exact(ex)
    fig_joint(ex)
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
