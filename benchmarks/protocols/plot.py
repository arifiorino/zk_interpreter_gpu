"""Plot verified single-proof latencies and their component benchmarks."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator
from matplotlib.lines import Line2D

BLUE = "#195fc2"
INK = "#152943"
SUB = "#4b6076"
STYLE = {
    "halo_gpu_public": ("Halo2-GPU", BLUE, "o", "-"),
    "halo_gpu": ("Halo2-GPU", BLUE, "o", "-"),
    "mega": ("MegaZK", "#008564", "D", "-"),
    "icicle": ("ICICLE", "#853a99", "s", "-"),
    "cuzk": ("cuZK", "#cd5012", "^", "--"),
    "blitzar": ("Blitzar", "#77522d", "P", "-"),
    "flash": ("FlashProve", "#ae2968", "v", "-"),
    "flash_native": ("FlashProve", "#ae2968", "v", "--"),
    "tensor": ("TensorZKP", "#6235ac", "s", "-"),
    "sql": ("Proof of SQL", "#966200", "P", "-"),
    "sql_first": ("Proof of SQL", "#966200", "P", "-"),
    "halo_cpu": ("Halo2 CPU", "#455768", "X", ":"),
}
K = list(range(10, 23, 2))
FIRST = ["flash", "tensor", "mega", "halo_gpu_public", "sql_first"]
OTHER = ["flash_native", "halo_gpu", "cuzk", "sql", "halo_cpu"]
PRIMARY = FIRST + ["cuzk", "halo_cpu"]


def xlabels(ks=K):
    return [f"$2^{{{k}}}$" for k in ks]


def series(data, b, op, ks=K):
    # Only the FlashProve transform uses the shifted domain.
    if b == "flash" and op == "ntt":
        op = "coset_ntt"
    return [(k, data[b, op, k]) for k in ks if (b, op, k) in data]


def draw(ax, data, op, backends, *, wide=False, ylim=None, ks=K):
    ax.set_yscale("log")
    ax.set_xlim(ks[0]-.41, ks[-1]+.41)
    ax.set_xticks(ks, xlabels(ks))
    ax.tick_params(length=0, colors=SUB, labelsize=11 if wide else 9.5, pad=5)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", color="#dce5ed", linewidth=.8)
    ax.grid(axis="x", color="#eff3f6", linewidth=.8)
    ax.spines[:].set_visible(False)
    for b in backends:
        label, color, marker, dash = STYLE[b]
        if op == "ntt" and b == "flash":
            label += " · coset"
            dash = "--"
        if op != "proof" and b == "cuzk":
            dash = "-"
        samples = series(data, b, op, ks)
        if not samples:
            continue
        x, y = zip(*samples)
        ax.plot(x, y, label=label, color=color, lw=2.25 if wide else 1.9, marker=marker,
                markersize=7.7 if wide else 5.9, mew=.7, mec="white", ls=dash)
    if ylim:
        ax.set_ylim(*ylim)
    lo, hi = ax.get_ylim()
    ticks = [m * 10.0**e for e in range(-4, 7) for m in (1, 2, 5) if lo < m * 10.0**e < hi]
    if len(ticks) > (11 if wide else 7):
        ticks = ticks[::2]
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,g}"))


def rule(fig, y):
    fig.add_artist(Line2D([.052,.966],[y,y],color="#d0dbe4",lw=1))


def time_string(t):
    if t is None:
        return "—"
    return f"{t:,.1f}" if t >= 100 else f"{t:.2f}"


def proof_plot(data, path):
    """Show each prover once. Use the first-result variant where available."""
    fig = plt.figure(figsize=(12.6, 9.35), dpi=155)
    fig.text(.055,.942,"Time to prove pointwise multiplication",weight="bold",fontsize=23,color=INK)
    fig.text(.056,.902,"Single proof   /   Median milliseconds   /   H100 NVL and CPU reference   /   Lower is faster",
             color=SUB,fontsize=11.7)
    ax = fig.add_axes([.091,.469,.862,.389])
    draw(ax, data, "proof", PRIMARY, wide=True)
    ax.set_ylabel("Milliseconds  ·  log scale", fontsize=10, color=SUB, labelpad=9)
    ax.set_xlabel("Number of products", fontsize=10.2, color=SUB, labelpad=5)
    xs = [.375 + .092*i for i in range(len(K))]
    labels = {"flash":"FlashProve · GPU rounds", "tensor":"TensorZKP · adapted",
              "sql_first":"Proof of SQL · first result", "cuzk":"cuZK · specialized",
              "halo_cpu":"Halo2 · CPU"}
    fig.text(.059,.367,"Implementation",weight="bold",fontsize=10.4,color=SUB)
    for x, text in zip(xs, xlabels()):
        fig.text(x,.367,text,ha="right",fontsize=11.2,color=SUB)
    rule(fig,.355)
    for i, b in enumerate(PRIMARY):
        name,color,m,style = STYLE[b]
        y = .329-.034*i
        fig.add_artist(Line2D([.059,.072,.085],[y,y,y],color=color,ls=style,
                              marker=m, markevery=[1],ms=6.8,lw=1.9,mec="white",mew=.6))
        fig.text(.094,y,labels.get(b,name),va="center",color=INK,fontsize=10.1)
        for x,k in zip(xs,K):
            fig.text(x,y,time_string(data.get((b,"proof",k))),va="center",
                     ha="right",color=INK,fontsize=10.6)
    rule(fig,.101)
    end_note = " CPU proofs stop at 2¹⁸." if ("halo_cpu","proof",20) not in data else ""
    fig.text(.056,.074,"The first five provers publish one product. cuZK and CPU Halo2 publish none." + end_note,
             fontsize=10,color=SUB)
    fig.text(.056,.050,"TensorZKP uses a new opening protocol. Proof of SQL includes selection over committed inputs. Setup and verification are excluded.",
             fontsize=9.5,color=SUB)
    fig.text(.056,.026,"GPU load varied across runs. Fields, commitments, visibility and masking differ. These timings describe the tested configurations.",
             fontsize=9.5,color=SUB)
    fig.savefig(path,facecolor="white")
    plt.close(fig)


def plot(data, path, *, extended=False):
    fig, axes = plt.subplots(4, 2, figsize=(13.5, 16.4), dpi=135)
    fig.subplots_adjust(left=.076, right=.966, bottom=.083, top=.876, hspace=.76, wspace=.23)
    title = "Large multiplication proofs and GPU primitives" if extended else "Multiplication proofs and GPU primitives"
    fig.text(.052, .955, title, fontsize=24, color=INK, weight="bold")
    fig.text(.053, .927, "NVIDIA H100 NVL    /    Median milliseconds per call    /    Logarithmic axes    /    Lower is faster",
             fontsize=11.5, color=SUB)
    rule(fig,.911)

    def panel(ax, op, title, subtitle, backends, ylim=None):
        ax.set_title(title, loc="left", weight="bold", fontsize=13.6, color=INK, pad=26)
        ax.text(0, 1.055, subtitle, transform=ax.transAxes, fontsize=9.6, color=SUB)
        ks = K
        if extended:
            operations = {op, "coset_ntt"} if op == "ntt" else {op}
            upper = max(k for b,what,k in data if b in backends and what in operations)
            ks = range(22, max(23,upper)+1)
        draw(ax, data, op, backends, ylim=ylim, ks=ks)
        ax.legend(loc="upper left", bbox_to_anchor=(0, -.147), ncol=len(backends), frameon=False,
                  fontsize=8.7, borderaxespad=0, handlelength=1.35, handletextpad=.43,
                  columnspacing=1.00, labelcolor=INK)
    proofs = [data[b,op,k] for b,op,k in data if op=="proof"]
    limits = (min(proofs)*.73, max(proofs)*1.38)
    panel(axes[0,0], "proof", "Proofs with the first product public",
          "N products  ·  SQL includes a final selection step", FIRST, limits)
    panel(axes[0,1], "proof", "Other complete proof configurations",
          "SQL returns all N products. The other four disclose none.", OTHER, limits)
    panel(axes[1,0], "quotient", "Quotient stage within the proof",
          "N products  ·  Both circuits disclose the first product", ["halo_gpu_public", "mega"])
    panel(axes[1,1], "bare_quotient", "Isolated multiplication quotient",
          "N evaluations  ·  Seven transforms, no commitments", ["halo_gpu", "icicle", "cuzk", "mega"])
    panel(axes[2,0], "msm", "MSM with inputs on device", "N BN254 G1 points  ·  Dense 254-bit scalars",
          ["halo_gpu", "icicle", "cuzk"])
    panel(axes[2,1], "msm_host", "MSM with inputs on host", "N BN254 G1 points  ·  Includes input transfers",
          ["halo_gpu", "icicle", "blitzar"])
    panel(axes[3,0], "ntt", "Forward NTT", "N field elements on device  ·  BN254 or Goldilocks",
          ["halo_gpu", "icicle", "cuzk", "mega", "flash"])
    panel(axes[3,1], "mul", "Elementwise multiplication",
          "N field products on device  ·  Arithmetic only", ["halo_gpu", "icicle", "mega"])
    fig.text(.053,.029,"FlashProve uses adapted GPU rounds on the left and its original CPU rounds on the right. TensorZKP uses a new opening protocol.",
             fontsize=9.6,color=SUB)
    foot = "The GPU was shared. Sizes without a verified measurement are omitted."
    if extended:
        foot = "Each panel ends at its largest tested size. GPU contention varied, including at the 2²² reference."
    fig.text(.053,.013,"cuZK uses a specialized Groth16 prover with a test key. " + foot,
             fontsize=9.6,color=SUB)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
