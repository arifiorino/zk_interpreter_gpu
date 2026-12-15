"""Comparison panels for the original and larger H100 proof sweeps."""
from statistics import median, stdev
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator
from plot import PRIMARY, OTHER, STYLE, INK, SUB, K, draw, plot, rule, xlabels
from report import OPS, LABELS


def short(t):
    if t is None:
        return "—"
    if t >= 1000:
        return f"{t/1000:,.2f} s"
    return f"{t:,.1f} ms"


def scaling(full, larger, dest, reduced):
    med={key:median(ts) for key,ts in full.items()}
    ext={key:median(ts) for key,ts in larger.items()}
    upper=max(k for b,op,k in ext if op=="proof")
    size=range(22,upper+1)
    fig=plt.figure(figsize=(14,9.6), dpi=150)
    fig.text(.054,.941,"Time to prove pointwise multiplication",fontsize=24,color=INK,weight="bold")
    fig.text(.055,.903,"Median per verified proof    /    Shared H100 NVL and CPU reference    /    Setup and verification excluded",
             fontsize=12,color=SUB)
    for x,ks,data,title in [(.089,K,med,"Original lengths"),(.56,size,ext,"Larger lengths and 2²² reference")]:
        ax=fig.add_axes([x,.473,.396,.339])
        ax.set_title(title,loc="left",fontsize=13.5,color=INK,pad=13,weight="bold")
        draw(ax,data,"proof",PRIMARY,ks=ks)
        ax.set_xlabel("Number of products",fontsize=10,color=SUB,labelpad=3)
        ax.set_ylabel("Milliseconds  ·  log scale",fontsize=9.5,color=SUB,labelpad=5)
        for b in PRIMARY:
            for k in ks:
                ts=(full if ks is K else larger).get((b,"proof",k))
                if not ts:
                    continue
                ax.vlines(k,min(ts),max(ts),color=STYLE[b][1],alpha=.58,lw=1.6,zorder=1)
    labels={"flash":"FlashProve · GPU rounds", "tensor":"TensorZKP · adapted",
            "sql_first":"Proof of SQL · first result", "cuzk":"cuZK · specialized",
            "halo_cpu":"Halo2 · CPU"}
    columns=[.958-(len(size)-1-i)*min(.113,.65/max(1,len(size)-1)) for i in range(len(size))]
    fig.text(.056,.371,"Larger lengths",weight="bold",fontsize=11.3,color=SUB)
    for x, label in zip(columns,xlabels(size)):
        fig.text(x,.371,label,ha="right",color=SUB,fontsize=11.6)
    rule(fig,.359)
    for i,b in enumerate(PRIMARY):
        name,color,marker,style=STYLE[b]
        y=.333-.034*i
        fig.add_artist(Line2D([.057,.070,.083],[y]*3,color=color,ls=style,
                             marker=marker,markevery=[1],ms=7,lw=2,mec="white",mew=.6))
        fig.text(.091,y,labels.get(b,name),va="center",color=INK,fontsize=10.4)
        for x,k in zip(columns,size):
            mark="*" if (b,"proof",k) in reduced else ""
            fig.text(x,y,short(ext.get((b,"proof",k)))+mark,va="center",ha="right",
                     fontsize=10.2,color=INK)
    rule(fig,.105)
    fig.text(.055,.076,"The right panel uses new 2²² trials when available. Bars show trial ranges. An asterisk marks a lower-memory prover configuration.",
             color=SUB,fontsize=10)
    fig.text(.055,.051,"The first five provers publish one product. cuZK and CPU Halo2 publish none. A dash means no verified measurement at that size.",
             color=SUB,fontsize=10)
    fig.text(.055,.026,"GPU load varied. TensorZKP uses a new opening protocol. The SQL plan includes a slice. Field, commitment and masking settings differ.",
             color=SUB,fontsize=10)
    fig.savefig(dest/"proof_scaling.png",facecolor="white")
    plt.close(fig)


RATE_NAMES = {"flash": "FlashProve · GPU", "tensor": "TensorZKP · adapted",
              "sql_first": "Proof of SQL · first", "cuzk": "cuZK · specialized"}


def rate_overview(data, ks, path, reduced, *, trials=None, checked=False):
    """Keep the chart and its table on the same measured sizes, including sparse endpoints."""
    fig = plt.figure(figsize=(14, 11.5 if checked else 9.6), dpi=150)
    fig.text(.054, .941, "Products proved per second", fontsize=24, weight="bold", color=INK)
    subtitle = ("H100 NVL and CPU reference    /    No competing GPU process detected    /    Higher is faster"
                if checked else "One proof at a time    /    Shared H100 NVL and CPU reference    /    Higher is faster")
    fig.text(.055, .902, subtitle, fontsize=12, color=SUB)
    ax = fig.add_axes([.084, .54, .873, .32] if checked else [.084, .47, .873, .39])
    draw(ax, data, "proof", PRIMARY, wide=True, ks=ks)
    if trials is not None:
        for (b, op, k), values in trials.items():
            ax.errorbar(k, data[b, op, k],
                        yerr=[[data[b, op, k] - min(values)], [max(values) - data[b, op, k]]],
                        fmt="none", capsize=3.5, elinewidth=1.6, color=STYLE[b][1], alpha=.8, zorder=1)
    elif ks[-1] > 22:
        ax.axvspan(22.5, ax.get_xlim()[1], color="#eff4fa", zorder=0)
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 5)))
    ax.set_xlabel("Products per proof", fontsize=10.5, color=SUB, labelpad=6)
    ax.set_ylabel("Millions of products per second  ·  log scale", fontsize=10, color=SUB, labelpad=7)

    # Give each measured exponent one column, including partial endpoints.
    step = .646 / max(1, len(ks) - 1)
    xs = [.958 - step * i for i in reversed(range(len(ks)))]
    header = .454 if checked else .368
    fig.text(.056, header, "Millions per second", weight="bold", color=SUB, fontsize=11)
    for x, label in zip(xs, xlabels(ks)):
        fig.text(x, header, label, ha="right", color=SUB, fontsize=11.5)
    rule(fig, header-.013)
    for i, b in enumerate(PRIMARY):
        name, color, marker, style = STYLE[b]
        y = .423 - .048 * i if checked else .329 - .034 * i
        fig.add_artist(Line2D([.057, .070, .083], [y]*3, color=color, ls=style,
                              marker=marker, markevery=[1], ms=7, lw=2, mec="white", mew=.6))
        fig.text(.091, y, RATE_NAMES.get(b, name), va="center", color=INK, fontsize=10.4)
        if checked:
            fig.text(.091, y-.018, "Sample SD", va="center", color=SUB, fontsize=8.6)
        for x, k in zip(xs, ks):
            key = b, "proof", k
            value = f"{data[key]:.3f}" if key in data else "—"
            fig.text(x, y, value + ("*" if key in reduced else ""), ha="right", va="center",
                     fontsize=10.3, color=INK if key in data else "#8191a3")
            if checked and key in data:
                sd = stdev(trials[key])
                label = f"{sd:.4f}" if sd >= .00005 or not sd else "<0.0001"
                fig.text(x, y-.018, label, ha="right", va="center", fontsize=8.6, color=SUB)
    rule(fig, .104)
    if trials is None:
        notes = ["Rates use median proof time, excluding setup and verification. Each series ends at its largest verified size.",
                 "The shaded region marks the later sweep. GPU contention changed between sweeps and may explain some of the change from 2²² to 2²³.",
                 "An asterisk marks a lower-memory configuration. Fields, commitments, public outputs and masking differ across implementations."]
    else:
        notes = ["Points show medians of three verified proofs after one warmup. Bars show the trial range. Setup and verification are excluded.",
                 "All points use the same H100 server. Timed GPU runs were serialized, but a separate workload shared the device and its utilization varied.",
                 "The configuration stays fixed within each series. Fields, commitments, public outputs and masking differ across implementations."]
        if checked:
            notes[0] = "Lines show median rates from three verified proofs after one warmup. Bars span the trial range. Each SD uses the three individual rates."
            notes[1] = "GPU groups started after 10 idle seconds. Sampling every 100 ms can miss brief activity. Timings exclude setup and verification."
    for y, note in zip((.075, .048, .021), notes):
        fig.text(.055, y, note, color=SUB, fontsize=10)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def rates(samples, path, reduced, *, overview=False):
    """Use the largest available proof size, independent of the other primitives."""
    first = 16 if overview else 23
    data = {(b, op, k): 2**k / (1000 * median(ts))
            for (b, op, k), ts in samples.items() if b in PRIMARY and op == "proof"
            and k >= first}
    if not data:
        return
    ks = sorted({k for b, op, k in data})
    if overview:
        return rate_overview(data, ks, path, reduced)
    fig = plt.figure(figsize=(14, 6.7), dpi=150)
    fig.text(.051, .905, "Products proved per second", fontsize=24, color=INK, weight="bold")
    fig.text(.052, .851, "One proof at a time    /    Shared H100 NVL and CPU reference    /    Higher is faster",
             fontsize=12, color=SUB)
    rule(fig, .815)
    ax = fig.add_axes([.08, .261, .354, .447])
    ax.set_title("Millions of products per second", loc="left", color=INK, weight="bold", fontsize=13, pad=15)
    draw(ax, data, "proof", PRIMARY, ks=ks)
    ax.set_xlabel("Products per proof", color=SUB, fontsize=10, labelpad=7)
    ax.set_ylabel("Millions per second  ·  log scale", color=SUB, fontsize=10, labelpad=6)
    title = "Largest verified proof for each configuration"
    headers = [(.74, "Products"), (.798, "Trials"), (.888, "Median"), (.961, "M/s")]
    fig.text(.483, .74, title, color=INK, weight="bold", fontsize=13)
    fig.text(.483, .68, "Implementation", fontsize=10, color=SUB)
    for x, name in headers:
        fig.text(x, .68, name, ha="right", fontsize=10, color=SUB)
    fig.add_artist(Line2D([.482, .964], [.66, .66], color="#d0dbe4", lw=1))
    for i, b in enumerate(PRIMARY):
        powers = [k for k in ks if (b, "proof", k) in data]
        if not powers:
            continue
        name, color, marker, style = STYLE[b]
        name = RATE_NAMES.get(b, name)
        y = .622 - .06 * i
        fig.add_artist(Line2D([.483, .495, .507], [y]*3, color=color, ls=style, marker=marker,
                              markevery=[1], ms=7, lw=2, mec="white", mew=.6))
        fig.text(.515, y, name, va="center", fontsize=10.1, color=INK)
        k = max(powers)
        key = b, "proof", k
        values = [xlabels([k])[0] + ("*" if key in reduced else ""), str(len(samples[key])),
                  short(median(samples[key])), f"{data[key]:.3f}"]
        for (x, _), value in zip(headers, values):
            fig.text(x, y, value, ha="right", va="center", fontsize=10.3, color=INK)
    rule(fig, .148)
    formula = "M/s is the number of products in one proof divided by its median proving time, in millions per second. Setup and verification are excluded."
    note = "An asterisk marks a lower-memory configuration. GPU contention, fields, public outputs and masking differ. The largest sizes reflect the resources available."
    fig.text(.052, .101, formula, fontsize=10, color=SUB)
    fig.text(.052, .057, note, fontsize=10, color=SUB)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def render(full,extra,dest,reduced):
    # Replace 2^22 with its contemporary repeat only on the large-size panels.
    larger={key:extra.get(key,ts) for key,ts in full.items() if key[2]>=22}
    ext={key:median(ts) for key,ts in larger.items()}
    scaling(full,larger,dest,reduced)
    rates(full, dest/"proof_rates.png", reduced, overview=True)
    rates(extra, dest/"proof_rates_large.png", reduced)
    plot(ext,dest/"large_latency.png",extended=True)
    text=["# Larger lengths", "",
          "Median wall time in milliseconds. The 2²² column uses the repeat sweep where available. "
          "All other 2²² entries come from the original comparison. A dash means no verified measurement. An asterisk marks a lower-memory prover configuration. "
          "See [methods](../../../benchmarks/protocols/README.md), [per-run ranges](run_summary.csv) and [trial data](samples.csv).",""]
    for op,title in OPS.items():
        available={b for b,what,k in ext if what==op and k>22}
        if not available:
            continue
        powers=range(22,max(k for b,what,k in ext if what==op)+1)
        text.extend(["## "+title,"","| Implementation | "+" | ".join(f"2^{k}" for k in powers)+" |",
                     "|---|"+"---:|"*len(powers)])
        for b in dict.fromkeys(PRIMARY+OTHER+list(LABELS)):
            if (b,op,22) not in ext and b not in available:
                continue
            label=LABELS[b]
            if op in ("proof","quotient"):
                label={"flash":"FlashProve, GPU rounds","halo_gpu":"Halo2-GPU, no public result",
                       "cuzk":"cuZK, specialized"}.get(b,label)
            text.append("| "+label+" | "+" | ".join(
                (f"{ext[b,op,k]:,.4f}"+("⁎" if (b,op,k) in reduced else "")) if (b,op,k) in ext else "—" for k in powers)+" |")
        text.append("")
    (dest/"tables.md").write_text("\n".join(text))
