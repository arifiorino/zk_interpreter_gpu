"""Plot the two timing boundaries from a run.py output directory."""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, StrMethodFormatter


def plot(directory):
    with (directory / "medians.csv").open() as f:
        rows = list(csv.DictReader(f))
    x = [int(r["log2_n"]) for r in rows]
    ink = "#152B43"
    grey = "#475E73"
    styles = [
        ("flash", "FlashProve", "#007B71", "o"),
        ("tensor", "TensorZKP", "#305BBC", "s"),
        ("blitzar", "Blitzar", "#AC5114", "^"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    fig.subplots_adjust(left=.073, right=.944, top=.73, bottom=.21, wspace=.3)
    fig.text(.035, .91, "Sumcheck proof generation on the H100 NVL",
             fontsize=19, weight="bold", color=ink)
    fig.text(.035, .846, "One degree-2 inner product  •  Median of 9 trials per length"
             "  •  Milliseconds, logarithmic scales", color=grey, fontsize=11)
    for ax, boundary, title, ticks in [
        (axes[0], "resident", "Inputs and proof on GPU", [.2, .3, .5, 1, 2, 3, 5]),
        (axes[1], "host", "Including host transfers", [.2, .5, 1, 2, 5, 10, 20, 50, 100]),
    ]:
        ax.set_title(title, loc="left", fontsize=13, color=ink, weight="bold", pad=12)
        ax.set_yscale("log")
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylim(ticks[0] * .90, ticks[-1] * (1.2 if boundary == "resident" else 1.55))
        ax.set_xticks(x[::2], [rf"$2^{{{k}}}$" for k in x[::2]])
        ax.set_xlim(x[0] - .27, x[-1] + 1.36)
        ax.grid(axis="y", color="#DFE6EA", lw=.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=grey, length=0, pad=6, labelsize=10)
        ax.set_xlabel("Entries per table", color=grey, labelpad=6)
        ax.set_ylabel("ms", rotation=0, color=grey, labelpad=10)
        for name, label, color, marker in styles:
            key = f"{name}_{boundary}_ms"
            if key not in rows[0]:
                continue
            y = [float(row[key]) for row in rows]
            ax.plot(x, y, lw=2.2, color=color, marker=marker, markersize=5,
                    linestyle="--" if name == "blitzar" else "-")
            ax.annotate(label, (x[1], y[1]), xytext=(4, 17 if boundary == "resident" else 10),
                        textcoords="offset points", ha="center", fontsize=10, weight="bold",
                        color=color, bbox=dict(facecolor="white", edgecolor="none", pad=.4))
            ax.annotate(f"{y[-1]:.3g}", (x[-1], y[-1]), xytext=(7, -3),
                        textcoords="offset points", fontsize=10, color=color, weight="bold")
    note = "Fields and transcripts differ. TensorZKP uses its single-proof CUDA-core path."
    if "blitzar_host_ms" in rows[0]:
        note += " Blitzar is a separate GPU library and requires host inputs."
    fig.text(.035, .044, note, fontsize=9.4, color=grey)
    fig.savefig(directory / "latency.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
