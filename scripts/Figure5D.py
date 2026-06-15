#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# =========================
# EDIT THESE SETTINGS ONLY
# =========================
PROTEIN_TSV = "PSMB4_PD_combined_protein.tsv"
GO_CSV      = "Proteasome_complex_GO_only_proteasome.csv"
BAIT_PREFIX = "PSMB4_PD_"

OUT_PNG = "RP_fraction_vs_CP_bar.png"
OUT_SVG = "RP_fraction_vs_CP_bar.svg"
OUT_PDF = "RP_fraction_vs_CP_bar.pdf"

COND_ORDER  = ["Ctrl", "PSMD5FL_OE", "PSMD5CT_OE"]
COND_LABELS = ["Ctrl", "FL", "CT"]

# Comparisons to annotate: each tuple is (cond_A, cond_B)
COMPARISONS = [("Ctrl", "PSMD5FL_OE"), ("Ctrl", "PSMD5CT_OE"), ("PSMD5FL_OE", "PSMD5CT_OE")]

EPS = 1.0
GROUPBY_OBSERVED = True
# =========================


def mean_pos(x: pd.Series) -> float:
    x = pd.to_numeric(x, errors="coerce")
    x = x[x > 0]
    return float(np.nanmean(x)) if len(x) else np.nan


def load_group_genes(go: pd.DataFrame, group: str):
    if group not in go.columns:
        return []
    return sorted(set(go[group].dropna().astype(str)))


def parse_cond_rep(colname: str, bait_prefix: str):
    core = colname.replace(" MaxLFQ Intensity", "")
    rep = int(core.split("_")[-1])
    cond = core.replace(bait_prefix, "")
    cond = "_".join(cond.split("_")[:-1])
    return cond, rep


def compute_rep_means_rp_cp(protein_tsv: str, go_csv: str, bait_prefix: str):
    df = pd.read_csv(protein_tsv, sep="\t")
    go = pd.read_csv(go_csv)

    data = df[~df["Gene"].isna()].copy()
    data["Gene_clean"] = data["Gene"].astype(str)
    if "Protein Probability" in data.columns:
        data = data.sort_values("Protein Probability", ascending=False).drop_duplicates("Gene_clean")

    genes_set = set(data["Gene_clean"])
    sample_cols = [c for c in data.columns if c.endswith("MaxLFQ Intensity") and c.startswith(bait_prefix)]
    if not sample_cols:
        raise ValueError(f"No MaxLFQ columns found with prefix: {bait_prefix}")

    rp_genes = [g for g in load_group_genes(go, "RP") if g in genes_set]
    cp_genes = [g for g in load_group_genes(go, "CP") if g in genes_set]

    sub = data[data["Gene_clean"].isin(set(rp_genes) | set(cp_genes))].copy()

    long = sub.melt(
        id_vars=["Gene_clean"],
        value_vars=sample_cols,
        var_name="sample",
        value_name="MaxLFQ",
    )
    long["MaxLFQ"] = pd.to_numeric(long["MaxLFQ"], errors="coerce")
    long[["condition", "replicate"]] = long["sample"].apply(lambda s: pd.Series(parse_cond_rep(s, bait_prefix)))
    long = long[long["condition"].isin(COND_ORDER)].copy()
    long["condition"] = pd.Categorical(long["condition"], categories=COND_ORDER, ordered=True)

    rp_rep = (
        long[long["Gene_clean"].isin(rp_genes)]
        .groupby(["condition", "replicate"], observed=GROUPBY_OBSERVED)["MaxLFQ"]
        .apply(mean_pos)
        .rename("RP_mean")
        .reset_index()
    )
    cp_rep = (
        long[long["Gene_clean"].isin(cp_genes)]
        .groupby(["condition", "replicate"], observed=GROUPBY_OBSERVED)["MaxLFQ"]
        .apply(mean_pos)
        .rename("CP_mean")
        .reset_index()
    )

    rep = rp_rep.merge(cp_rep, on=["condition", "replicate"], how="outer").sort_values(["condition", "replicate"])
    return rep


def pval_to_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    else:
        return "ns"


def draw_bracket(ax, x1: float, x2: float, y: float, p: float,
                 bracket_h_frac: float = 0.02, fontsize: int = 10):
    """
    Draw a significance bracket between bar positions x1 and x2 at height y.
    Annotates with both star(s) and exact p-value on two lines.
    bracket_h_frac: bracket tick height as a fraction of current y-axis range.
    """
    ymin, ymax = ax.get_ylim()
    h = (ymax - ymin) * bracket_h_frac

    # horizontal bar + vertical ticks
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.0, color="black")

    stars = pval_to_stars(p)
    p_str = f"p = {p:.3f}" if p >= 0.001 else f"p = {p:.2e}"
    label = f"{stars}\n{p_str}"

    ax.text(
        (x1 + x2) / 2, y + h * 1.2,
        label,
        ha="center", va="bottom",
        fontsize=fontsize,
        linespacing=1.4,
    )


def main():
    rep = compute_rep_means_rp_cp(PROTEIN_TSV, GO_CSV, BAIT_PREFIX)

    # RP fraction relative to CP, per replicate
    rep["RP_over_CP"] = (rep["RP_mean"] + EPS) / (rep["CP_mean"] + EPS)
    rep["RP_percent_of_CP"] = 100.0 * rep["RP_over_CP"]

    # condition summary
    summ = (
        rep.groupby("condition", observed=GROUPBY_OBSERVED)["RP_percent_of_CP"]
        .agg(["mean", "std", "count"])
        .reindex(COND_ORDER)
        .reset_index()
    )

    x = np.arange(len(COND_ORDER))
    means = summ["mean"].astype(float).values
    sds = summ["std"].astype(float).values

    fig, ax = plt.subplots(1, 1, figsize=(6.8, 5.4))

    ax.bar(x, means, yerr=sds, capsize=4)

    # dots: replicate points with jitter
    rng = np.random.default_rng(0)
    for i, c in enumerate(COND_ORDER):
        y = rep.loc[rep["condition"] == c, "RP_percent_of_CP"].astype(float).values
        if len(y) == 0:
            continue
        jitter = (rng.random(len(y)) - 0.5) * 0.15
        ax.scatter(np.full(len(y), x[i]) + jitter, y, s=30, marker="o", edgecolors="k", linewidths=0.4)

    ax.set_xticks(x)
    ax.set_xticklabels(COND_LABELS, fontsize=12)
    ax.set_ylabel("RP as % of CP (per replicate)", fontsize=12)
    ax.set_title("RP abundance relative to CP", fontsize=13)

    # ensure y starts at 0 and expand headroom for brackets
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(0, ymax * 1.35)

    # --- Student's t-test and bracket annotation ---
    ctrl_vals = rep.loc[rep["condition"] == "Ctrl", "RP_percent_of_CP"].dropna().values

    bracket_positions = []
    for cond_a, cond_b in COMPARISONS:
        a_vals = rep.loc[rep["condition"] == cond_a, "RP_percent_of_CP"].dropna().values
        b_vals = rep.loc[rep["condition"] == cond_b, "RP_percent_of_CP"].dropna().values
        if len(a_vals) < 2 or len(b_vals) < 2:
            print(f"Warning: not enough replicates for {cond_a} vs {cond_b}, skipping.")
            continue
        _, p = stats.ttest_ind(a_vals, b_vals, equal_var=True)   # Student's
        xi = COND_ORDER.index(cond_a)
        xj = COND_ORDER.index(cond_b)
        bracket_positions.append((xi, xj, p))
        print(f"Student's t-test  {cond_a} vs {cond_b}: p = {p:.4f}  ({pval_to_stars(p)})")

    # Stack brackets so they don't overlap
    # Base height: slightly above the tallest bar + error bar in each comparison
    BRACKET_STEP_FRAC = 0.12   # each additional bracket rises by this fraction of ymax

    _, ymax_now = ax.get_ylim()
    for k, (xi, xj, p) in enumerate(bracket_positions):
        # find the highest data point among the two bars (mean + sd)
        top_a = means[xi] + sds[xi]
        top_b = means[xj] + sds[xj]
        # also consider replicate dots
        pts_a = rep.loc[rep["condition"] == COND_ORDER[xi], "RP_percent_of_CP"].max()
        pts_b = rep.loc[rep["condition"] == COND_ORDER[xj], "RP_percent_of_CP"].max()
        base = max(top_a, top_b, pts_a, pts_b) * 1.05
        bracket_y = base + k * ymax_now * BRACKET_STEP_FRAC
        draw_bracket(ax, xi, xj, bracket_y, p, bracket_h_frac=0.025, fontsize=10)

    plt.tight_layout()

    # --- Figure legend ---
    legend_text = (
        "Figure. RP abundance relative to CP upon PSMD5 overexpression.\n"
        "Mean RP (19S regulatory particle) MaxLFQ intensity as a percentage of mean CP (20S core particle) "
        "MaxLFQ intensity, calculated per biological replicate. Bars represent the mean ± SD of three "
        "independent replicates (dots). Ctrl, empty-vector control; FL, full-length PSMD5 overexpression; "
        "CT, C-terminal domain of PSMD5 (PSMD5\u0394N) overexpression. Significance brackets indicate "
        "two-sample Student\u2019s t-test p-values; *\u202fp\u202f<\u202f0.05, **\u202fp\u202f<\u202f0.01, "
        "***\u202fp\u202f<\u202f0.001, ns\u202fp\u202f\u2265\u202f0.05."
    )
    fig.text(
        0.5, -0.04, legend_text,
        ha="center", va="top", fontsize=8.5,
        wrap=True, color="#333333",
        transform=fig.transFigure,
    )

    plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.savefig(OUT_SVG, bbox_inches="tight")
    plt.savefig(OUT_PDF, bbox_inches="tight")
    plt.close()

    print("Saved:", OUT_PNG)
    print("Saved:", OUT_SVG)
    print("Saved:", OUT_PDF)
    print(summ)


if __name__ == "__main__":
    main()
