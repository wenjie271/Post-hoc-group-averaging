"""The paper's figures and tables, from the output of errors.py and errors_statistics.py (no model calls).

    python production.py      # -> config.pictures_dir/*.png and config.tables_file

Figures (one function each, returning the matplotlib figure; save_figure writes it):
    plot_snapshots(dataset)   field of the baseline, the averaged model and the simulation at four times
    plot_losses(dataset)      VRMSE of one field vs time index t
    plot_vmse_vs_n()          VMSE at the first predicted frame vs 1/n, with R(Q_G M) + Δ/n
    plot_gain_split()         R_t(M) - R_t(Q_n M) = A_t + D_t + V_t vs predicted frame t
Tables (one function each, returning (markdown, latex); the LaTeX has no caption):
    vrmse_table()             VRMSE per dataset, start, model and column; ± std over the seeds
    asymmetry_table()         relative one-step and rollout loss asymmetry with Holm-corrected p-values
"""

import json

import matplotlib.pyplot as plt
import numpy as np

import args
import config as cfg

FIGURES = {  # file name: (function, arguments)
    "active_matter_snapshots.png": ("plot_snapshots", ["active_matter"]),
    "gray_scott_snapshots.png": ("plot_snapshots", ["gray_scott_reaction_diffusion"]),
    "active_matter_losses.png": ("plot_losses", ["active_matter"]),
    "gray_scott_losses.png": ("plot_losses", ["gray_scott_reaction_diffusion"]),
    "gray_scott_vmse_vs_n.png": ("plot_vmse_vs_n", []),
    "gray_scott_gain_split.png": ("plot_gain_split", []),
}
FONT, FONT2 = 16, 14  # labels, ticks and legends

# Table layout: datasets in subtable order (two per row) with their LaTeX labels; model names.
LAYOUT = [("active_matter", "active_matter_table"), ("gray_scott_reaction_diffusion", "gray_scott_table"),
          ("rayleigh_benard", "rayleigh_benard_table"), ("turbulent_radiative_layer_2D", "radiative_table")]
NAMES = {"none": "Baseline", "d4": "$D_4$", "t2_n1": r"$\mathbb{T}^2$", "d1_ax0": "$D_1$", "s1_n1_ax0": "$S^1$",
         "s1_n8_ax0": "$S^1$"}
TRL = "turbulent_radiative_layer_2D"  # its S^1 rows differ in n: named S^1_{n=1}, S^1_{n=8}


def statistics() -> dict:
    return json.loads(cfg.statistics_file.read_text())


def save_figure(fig, name: str) -> None:
    """Write fig to config.pictures_dir/name."""
    cfg.pictures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.pictures_dir / name, bbox_inches="tight", dpi=100)


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------


def plot_snapshots(dataset: str):
    """Rows: baseline, averaged model (the two ops of args.snapshots), simulation; columns: the times of
    args.snapshots (frame start + t). Color scale per column: that of the simulation."""
    data = np.load(cfg.snapshot_file(dataset))
    times = args.snapshots[dataset]["times"]
    fig, ax = plt.subplots(3, 4)
    for i, t in enumerate(times):
        rows = [data["predictions"][0, i], data["predictions"][1, i], data["reference"][i]]
        vmin, vmax = rows[2].min(), rows[2].max()
        for r, field in enumerate(rows):
            ax[r, i].pcolormesh(data["x"], data["y"], field, vmin=vmin, vmax=vmax)
            if i != 0:
                ax[r, i].yaxis.set_visible(False)
        ax[0, i].set_title(f"{t}", fontsize=FONT)
    for r, label in enumerate(["Baseline", "Equivariant", "Simulation"]):
        ax[r, 0].set_ylabel(label, fontsize=FONT)
        ax[r, 0].set_yticks([], labels=[])
    for a in ax.flat:
        a.xaxis.set_visible(False)
        a.set_aspect("equal")
    fig.tight_layout()
    return fig


LOSS_STYLE = {  # op label: (legend label, line style)
    "none": ("Baseline", {}),
    "t2_n1": (r"Equivariant $T^2$", {"linestyle": "dashed", "color": "tab:orange"}),
    "d4": (r"Equivariant $D_4$", {"linestyle": "dashdot", "color": "tab:green"}),
}
LOSS_AXES = {  # dataset: x limits, y limits, x ticks, legend position
    "active_matter": ((0, 25), (0, 1.7), None, "upper left"),
    "gray_scott_reaction_diffusion": ((0, 400), (0, 1.3), [0, 100, 200, 300, 400], "lower right"),
}


def plot_losses(dataset: str):
    """VRMSE of the field of args.losses vs time index t (0..3: the input frames), mean over trajectories and
    seeds. Grey dashed line: VRMSE 1, the error of predicting the spatial mean."""
    curves = statistics()["losses"][dataset]
    xlim, ylim, xticks, legend = LOSS_AXES[dataset]
    fig, ax = plt.subplots()
    for op in args.losses[dataset]["ops"]:
        label, style = LOSS_STYLE[op.label]
        ax.plot(curves[op.label], label=label, **style)
    ax.axhline(1, color="grey", linestyle="dashed")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    if xticks is not None:
        ax.set_xticks(xticks)
    ax.set_xlabel(r"$t$", fontsize=FONT)
    ax.set_ylabel(r"$\operatorname{VRMSE}$", fontsize=FONT)
    ax.tick_params(labelsize=FONT2)
    ax.legend(loc=legend, fontsize=FONT2)
    return fig


def plot_vmse_vs_n():
    """VMSE at the first predicted frame vs 1/n: R(Q_n M), the line R(Q_G M) + Δ/n (intercept and slope from
    the spreads of n >= 2, not fitted), and the baseline at 1/n = 1."""
    s = statistics()["nscan"]
    ns, vmse = np.array(s["n"]), np.array(s["vmse"])
    has = ns > 1
    spread = np.array([x for x in s["spread"] if x is not None])
    r_q = (vmse[has] - spread / ns[has]).mean()  # estimate of R(Q_G M)
    fig, ax = plt.subplots()
    ax.plot([0, 1], r_q + spread.mean() * np.array([0, 1]), linestyle="dashed", color="grey",
            label=r"$\mathcal{R}(Q_GM) + \Delta/n$")
    ax.plot(1 / ns, vmse, "o", color="tab:orange", markersize=8, label=r"$\mathcal{R}(Q_nM)$")
    ax.plot(1, s["baseline"], "x", color="black", markersize=12, markeredgewidth=2, label=r"Baseline $\mathcal{R}(M)$")
    ax.set_xlim(-0.03, 1.05)
    ax.tick_params(labelsize=FONT2)
    ax.yaxis.get_offset_text().set_fontsize(FONT2)
    ax.set_xlabel(r"$1/n$", fontsize=FONT)
    ax.set_ylabel(r"$\operatorname{VMSE}$", fontsize=FONT)
    ax.legend(loc="lower right", fontsize=FONT2)
    return fig


def plot_gain_split():
    """R_t(M) - R_t(Q_n M) = A_t + D_t + V_t vs predicted frame t for the largest n of args.nscan, mean over
    trajectories; shaded band: ± one std over the seeds."""
    s = statistics()["nscan"]
    n = s["n"][-1]
    split = s["split"]
    t = np.arange(1, len(split["total"]) + 1)
    fig, ax = plt.subplots()
    for term, label, style in [
            ("A", r"$\mathcal{A}_t$: $M \to T_gM$", dict(color="tab:purple")),
            ("D", r"$\mathcal{D}_t$: $T_gM \to Q_1M$", dict(color="tab:orange", linestyle="dashdot")),
            ("V", rf"$\mathcal{{V}}_t$: $Q_1M \to Q_{{{n}}}M$", dict(color="tab:green", linestyle="dashed"))]:
        per_seed = np.array(split[term])  # (seed, t)
        mean, std = per_seed.mean(axis=0), per_seed.std(axis=0, ddof=1)
        line, = ax.plot(t, mean, label=label, **style)
        ax.fill_between(t, mean - std, mean + std, color=line.get_color(), alpha=0.25, linewidth=0)
    ax.plot(t, split["total"], linestyle="dotted", color="black", linewidth=2, label=rf"total: $M \to Q_{{{n}}}M$")
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_xlim(1, t[-1])
    ax.tick_params(labelsize=FONT2)
    ax.yaxis.get_offset_text().set_fontsize(FONT2)
    ax.set_xlabel(r"$t$", fontsize=FONT)
    ax.set_ylabel(r"$\operatorname{VMSE}$ difference", fontsize=FONT)
    ax.legend(loc="upper left", fontsize=FONT2)
    return fig


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------


def model_name(dataset: str, label: str) -> str:
    if dataset == TRL and label != "none":
        return rf"$S^1_{{n={label.split('_n')[1].split('_')[0]}}}$"
    return NAMES[label]


def fmt(x: float) -> str:
    """3 decimals; one significant digit if that rounds to 0.000."""
    s = f"{x:.3f}"
    if s == "0.000":
        s = np.format_float_positional(x, precision=1, unique=False, fractional=False, trim="-")
    return s


def fmt_signed(x: float) -> str:
    """Signed, 3 decimals; one significant digit if that rounds to 0.000."""
    s = f"{x:+.3f}"
    if s in ("+0.000", "-0.000"):
        s = ("+" if x >= 0 else "-") + fmt(abs(x))
    return s


def fmt_p(p: float) -> str:
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def tex_p(p: float) -> str:
    s = fmt_p(p)
    if "e" in s:
        m, e = s.split("e")
        return rf"${m}\cdot 10^{{{int(e)}}}$"
    return s


def pad(s: str, width: int) -> str:
    """Phantom digits in front, so that the decimal points align."""
    missing = width - len(s.split(".")[0])
    return (r"\phantom{" + "0" * missing + "}" if missing > 0 else "") + s


def pair_targets(sizes: list) -> list:
    """Rows per block of each subtable: those of the larger subtable of its pair (left/right neighbors)."""
    return [[max(a, b) for a, b in zip(sizes[i - i % 2], sizes[i - i % 2 + 1])] for i in range(len(sizes))]


def latex_table(subtables: list, sizes: list, preamble: list, label: str, row_break: str) -> str:
    """Table environment with the subtables (two per row, top-aligned) and no caption. subtables[i](targets):
    the lines of subtable i, padded with empty rows to targets (rows per block)."""
    lines = [r"\begin{table}[t]", r"    \scriptsize", r"    \renewcommand{\arraystretch}{1.1}", *preamble,
             r"    \centering"]
    for i, (make, targets) in enumerate(zip(subtables, pair_targets(sizes))):
        lines += [r"    \begin{subtable}[t]{0.48\textwidth}", r"        \centering", *make(targets),
                  r"    \end{subtable}" + ("~" if i % 2 == 0 else (row_break if i == 1 else ""))]
    return "\n".join(lines + [rf"    \label{{{label}}}", r"\end{table}"])


def subtable_end(dataset: str, label: str) -> list:
    tex_name = dataset.replace("_", r"\_")
    return [r"            \bottomrule", r"        \end{tabular}", rf"        \caption{{\texttt{{{tex_name}}}}}",
            rf"        \label{{{label}}}"]


def vrmse_table() -> tuple[str, str]:
    """VRMSE table as (markdown, LaTeX). Mean over trajectories, fields and seeds; ± std over the seeds below
    the random models; the lowest value per column and start (at 3 decimals) is bold."""
    data = statistics()["vrmse_table"]
    md, subtables, sizes = [], [], []
    for dataset, label in LAYOUT:
        columns = [str(c) for c in args.tables[dataset]["columns"]] + ["Rollout"]
        blocks = data[dataset]
        md += [f"**{dataset}**", "", "| Model | Start | " + " | ".join(columns) + " |",
               "|---|---|" + "---|" * len(columns)]
        for start, rows in blocks.items():
            best = [min(round(r["cells"][j][0], 3) for r in rows) for j in range(len(columns))]
            for r in rows:
                cells = []
                for j, (mean, std) in enumerate(r["cells"]):
                    s = f"{mean:.3f}" + ("" if std is None else f" ± {fmt(std)}")
                    cells.append(f"**{s}**" if round(mean, 3) == best[j] else s)
                md.append(f"| {model_name(dataset, r['op'])} | {start} | " + " | ".join(cells) + " |")
        md.append("")
        sizes.append([sum(1 + any(std is not None for _, std in r["cells"]) for r in rows) for rows in blocks.values()])

        def make(targets, dataset=dataset, label=label, columns=columns, blocks=blocks):
            k = len(columns)
            lines = [r"        \begin{tabular}[t]{@{}lc" + r"r@{\,}l" * k + "@{}}", r"            \toprule",
                     "            Model & Start & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{c}}}" for c in columns)
                     + r" \\ \midrule"]
            for b, (start, rows) in enumerate(blocks.items()):
                if b:
                    lines += ["", r"            \midrule", ""]
                n_lines = sum(1 + any(std is not None for _, std in r["cells"]) for r in rows)
                widths = [max(len(f"{r['cells'][j][0]:.3f}".split(".")[0]) for r in rows) for j in range(k)]
                best = [min(round(r["cells"][j][0], 3) for r in rows) for j in range(k)]
                for i, r in enumerate(rows):
                    first = rf"\multirow{{{n_lines}}}{{*}}{{{start}}}" if i == 0 else ""
                    mean_cells, std_cells = [], []
                    for j, (mean, std) in enumerate(r["cells"]):
                        s = pad(f"{mean:.3f}", widths[j])
                        mean_cells.append(f"& {rf'\textbf{{{s}}}' if round(mean, 3) == best[j] else s}")
                        if std is not None:
                            std_cells.append(rf"$\pm$ & {pad(fmt(std), widths[j])}")
                    lines.append(f"            {model_name(dataset, r['op'])} & {first} & " + " & ".join(mean_cells)
                                 + r" \\")
                    if std_cells:
                        lines.append("             & & " + " & ".join(std_cells) + r" \\")
                lines[-1] += r" \\" * (targets[b] - n_lines)
            return lines + subtable_end(dataset, label)

        subtables.append(make)
    latex = latex_table(subtables, sizes, [r"    \setlength{\tabcolsep}{3pt}"], "table", r"\\[2em]")
    return "\n".join(md), latex


def asymmetry_table() -> tuple[str, str]:
    """Asymmetry table as (markdown, LaTeX): A_1/R(M) (VMSE) and the rollout asymmetry (VRMSE, shift groups)
    per dataset, start and group, with Holm-corrected p-values; "--" where not measured."""
    data = statistics()["asymmetry"]
    md = []
    subtables, sizes = [], []
    for dataset, label in LAYOUT:
        blocks = data[dataset]
        md += [f"**{dataset}**", "", "| Group | Start | A₁/R(M) | p | Rollout | p |", "|---|---|---|---|---|---|"]
        for start, rows in blocks.items():
            for r in rows:
                rollout = ["—", "—"] if r["rollout"] is None else [fmt_signed(r["rollout"]), fmt_p(r["p_rollout"])]
                md.append(f"| {NAMES[r['op']]} | {start} | {fmt_signed(r['first'])} | {fmt_p(r['p_first'])} | "
                          + " | ".join(rollout) + " |")
        md.append("")
        sizes.append([len(rows) for rows in blocks.values()])

        def make(targets, dataset=dataset, label=label.removesuffix("_table") + "_asymmetry", blocks=blocks):
            lines = [r"        \begin{tabular}[t]{@{}lcrrrr@{}}", r"            \toprule",
                     r"            Group & Start & $\mathcal{A}_1/\mathcal{R}(M)$ & $p$ & Rollout & $p$ \\ \midrule"]
            for b, (start, rows) in enumerate(blocks.items()):
                if b:
                    lines += ["", r"            \midrule", ""]
                for i, r in enumerate(rows):
                    cells = [f"${fmt_signed(r['first'])}$", tex_p(r["p_first"])]
                    cells += ["--", "--"] if r["rollout"] is None else [f"${fmt_signed(r['rollout'])}$",
                                                                        tex_p(r["p_rollout"])]
                    first = rf"\multirow{{{len(rows)}}}{{*}}{{{start}}}" if i == 0 else ""
                    lines.append(f"            {NAMES[r['op']]} & {first} & " + " & ".join(cells) + r" \\")
                lines[-1] += r" \\" * (targets[b] - len(rows))
            return lines + subtable_end(dataset, label)

        subtables.append(make)
    latex = latex_table(subtables, sizes, [], "asymmetry_table", r"\\")
    return "\n".join(md), latex


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------


def main() -> None:
    for name, (function, arguments) in FIGURES.items():
        fig = globals()[function](*arguments)
        save_figure(fig, name)
        plt.close(fig)
        print(f"saved {cfg.pictures_dir / name}")
    header = [r"% The tables of the paper, generated by production.py from the_well_errors/statistics.json.",
              r"% Needs \usepackage{booktabs, multirow, subcaption}. Captions: in the paper."]
    cfg.tables_file.parent.mkdir(parents=True, exist_ok=True)
    cfg.tables_file.write_text("\n".join(header + [vrmse_table()[1], "", "", asymmetry_table()[1], ""]))
    print(f"saved {cfg.tables_file}")


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
