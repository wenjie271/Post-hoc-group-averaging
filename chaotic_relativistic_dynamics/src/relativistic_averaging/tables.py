"""
The paper's table: test-set mean of the invariant error d after 1, 10 and 100 autoregressive
steps and the rollout loss (sum over steps 1..15), for the baseline and the three averages,
each column followed by the Holm-adjusted permutation p value against the baseline.

    rollout_table   the table as data, from the stored errors and statistics
    to_markdown     human-readable version (notebook)
    to_latex        LaTeX tabular only: no float, no caption
    write_latex     write it to docs/table.tex
"""

from __future__ import annotations

from pathlib import Path

from .config import PREDICTORS, TABLE_PATH
from .errors import table_columns


def rollout_table(errors, stats):
    """errors: errors.load(); stats: statistics.load(). Returns dict with
    columns (headers), rows {name: [mean per column]}, p {name: [Holm p per column]},
    best [min per column], floor (smallest attainable Holm p)."""
    steps, n_rollout = stats["steps"], stats["n_rollout"]
    rows = {n: table_columns(errors["d"][n], steps, n_rollout).mean(axis=0).tolist()
            for n in PREDICTORS}
    best = [min(v[j] for v in rows.values()) for j in range(len(steps) + 1)]
    return dict(columns=[str(s) for s in steps] + ["Rollout"], rows=rows, p=stats["p_holm"],
                best=best, floor=stats["floor"])


def _fmt_p(p, floor):
    """Four decimals; the permutation floor (an upper bound, p <= floor) is printed as the floor."""
    if p <= floor * (1 + 1e-9):
        return f"{floor:.4f}"
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def _cells(table, name, bold):
    """Error and p cells of one row; bold(x) marks the best value of a column."""
    out = []
    for j, v in enumerate(table["rows"][name]):
        x = f"{v:.4f}"
        out.append(bold(x) if v == table["best"][j] else x)
        out.append(_fmt_p(table["p"][name][j], table["floor"]) if name in table["p"] else "--")
    return out


def to_markdown(table):
    """The table as Markdown; best value per column in bold."""
    head = ["Model"] + [h for c in table["columns"] for h in (c, "p")]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, label in PREDICTORS.items():
        lines.append("| " + " | ".join([label] + _cells(table, name, lambda x: f"**{x}**")) + " |")
    return "\n".join(lines)


def to_latex(table):
    """The table as a LaTeX tabular (booktabs); best value per column in bold."""
    head = " & ".join(["Model"] + [f"{c} & $p$" for c in table["columns"]])
    body = [f"    {label} & " + " & ".join(_cells(table, name, lambda x: rf"\textbf{{{x}}}"))
            .replace("<0.0001", "$<$0.0001") + r" \\" for name, label in PREDICTORS.items()]
    return "\n".join([rf"\begin{{tabular}}{{l{'cc' * len(table['columns'])}}}",
                      r"    \toprule", f"    {head} \\\\", r"    \midrule", *body,
                      r"    \bottomrule", r"\end{tabular}", ""])


def write_latex(latex, path=TABLE_PATH):
    """Write the LaTeX tabular. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(latex)
    return path
