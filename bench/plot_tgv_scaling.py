"""Plot results of bench/tgv_scaling.sh: time per iteration vs grid size per implementation.

Usage:
    python bench/plot_tgv_scaling.py results/tgv_scaling_<jobid>/results.txt [more results.txt ...] [-o out.png]

Takes the median over repeats (bars show min-max when there are several),
prints a table and saves a PNG (default: next to the first results file).
"""
import argparse
import math
import os
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Fixed order and colour per implementation, so a colour always means the same code.
IMPLS = {
    "c":           {"label": "C",           "color": "#2a78d6", "marker": "o"},
    "numpy":       {"label": "NumPy",       "color": "#eb6834", "marker": "s"},
    "numpy-naive": {"label": "NumPy naive", "color": "#1baf7a", "marker": "^"},
    # C with OpenMP: shades of the C blue, darker = more threads
    "c-2t":        {"label": "C 2 threads", "color": "#8ab8ee", "marker": "o"},
    "c-4t":        {"label": "C 4 threads", "color": "#5b9be3", "marker": "o"},
    "c-8t":        {"label": "C 8 threads", "color": "#2f7fd8", "marker": "o"},
    "c-16t":       {"label": "C 16 threads", "color": "#1d5fae", "marker": "o"},
    "c-32t":       {"label": "C 32 threads", "color": "#123f75", "marker": "o"},
    "c-64t":       {"label": "C 64 threads", "color": "#0a2546", "marker": "o"},
}
TEXT, MUTED, GRID = "#1a1a19", "#6b6a63", "#e4e3dd"


def parse(paths):
    """Return {impl: {n: [ms_per_step, ...]}} and the '#' header lines."""
    data = defaultdict(lambda: defaultdict(list))
    header = []
    for path in paths:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line.startswith("#"):
                    header.append(line.lstrip("# "))
                elif line.startswith("RESULT"):
                    kv = dict(tok.split("=", 1) for tok in line.split()[1:])
                    impl = kv["impl"]
                    threads = int(kv.get("threads", 1))
                    if threads > 1:  # each thread count is its own series
                        impl = f"{impl}-{threads}t"
                    data[impl][int(kv["n"])].append(float(kv["ms_per_step"]))
    return data, header


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+", help="results.txt file(s) from tgv_scaling.sh")
    ap.add_argument("-o", "--out", help="output image (default: tgv_scaling.png next to the first input)")
    args = ap.parse_args()

    data, header = parse(args.results)
    if not data:
        raise SystemExit("no RESULT lines found")
    out = args.out or os.path.join(os.path.dirname(args.results[0]), "tgv_scaling.png")

    # Table view (also the numbers behind the plot)
    print(f"{'impl':<12} {'n':>5} {'cells':>12} {'reps':>4} {'median ms/it':>13} {'min':>10} {'max':>10}")
    order = [i for i in IMPLS if i in data] + sorted(set(data) - set(IMPLS))
    for impl in order:
        for n in sorted(data[impl]):
            v = data[impl][n]
            print(f"{impl:<12} {n:>5} {n**3:>12} {len(v):>4} {statistics.median(v):>13.3f} {min(v):>10.3f} {max(v):>10.3f}")

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    all_n = sorted({n for impl in data for n in data[impl]})
    ends = []  # (x, y, label) of each line's last point, for direct labels
    for impl in order:
        style = IMPLS.get(impl, {"label": impl, "color": MUTED, "marker": "D"})
        ns = sorted(data[impl])
        med = [statistics.median(data[impl][n]) for n in ns]
        lo = [m - min(data[impl][n]) for m, n in zip(med, ns)]
        hi = [max(data[impl][n]) - m for m, n in zip(med, ns)]
        ax.errorbar(ns, med, yerr=[lo, hi], color=style["color"], marker=style["marker"],
                    markersize=6, linewidth=2, capsize=3, elinewidth=1,
                    markeredgecolor="white", markeredgewidth=1.5, label=style["label"], zorder=3)
        ends.append([ns[-1], med[-1], style["label"]])

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(all_n)
    ax.set_xticklabels([str(n) for n in all_n])
    ax.minorticks_off()
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(all_n[0] / 1.15, all_n[-1] * 1.6)   # room for the direct labels
    ax.set_xlabel("grid size n  (n³ cells)", color=TEXT)
    ax.set_ylabel("time per iteration [ms]  (lower is better)", color=TEXT)
    ax.set_title("Taylor-Green vortex, D3Q19: time per iteration vs grid size", color=TEXT, loc="left",
                 fontsize=11, pad=28)

    # Direct labels at line ends, pushed apart (in log-y) so close lines don't overlap
    lo_y, hi_y = (math.log10(v) for v in ax.get_ylim())
    gap = 0.05 * (hi_y - lo_y)
    for x in {e[0] for e in ends}:
        group = sorted((e for e in ends if e[0] == x), key=lambda e: e[1])
        ys = [math.log10(e[1]) for e in group]
        for i in range(1, len(ys)):
            ys[i] = max(ys[i], ys[i - 1] + gap)
        for (x, y, label), ly in zip(group, ys):
            ax.annotate(label, (x, y), xytext=(x * 1.08, 10 ** ly), textcoords="data",
                        va="center", fontsize=9, color=TEXT)

    ax.grid(True, which="major", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=min(len(order), 4),
              fontsize=9, borderaxespad=0.2, handlelength=2.5)

    # Provenance (node, cpu, git, versions) from the results header
    info = [h for h in header if h.startswith(("cpu=", "git=", "gcc=", "job="))]
    if info:
        fig.text(0.01, 0.01, "   ".join(dict.fromkeys(info)), fontsize=6, color=MUTED, ha="left", va="bottom")

    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
