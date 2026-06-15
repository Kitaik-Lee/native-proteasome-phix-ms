#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# =========================
# EDIT THESE SETTINGS ONLY
# =========================
RPN1_TSV = "RPN1_PD_combined_protein.tsv"
GO_CSV   = "Proteasome_complex_GO_only_proteasome.csv"

OUT_PNG = "RPN1PD_barplot_baselineRP_CP_PSMD5_TXNL1.png"
OUT_SVG = "RPN1PD_barplot_baselineRP_CP_PSMD5_TXNL1.svg"

COND_ORDER  = ["Ctrl", "PSMD5FL_OE", "PSMD5CT_OE"]
COND_LABELS = ["Ctrl", "FL", "CT"]

EPS = 1.0
GROUPBY_OBSERVED = True

COLORS = {
    "RP":    "#1f77b4",
    "CP":    "#4B0082",
    "PSMD5": "#2ca02c",
    "TXNL1": "#B8860B",
}

DOT_SIZE    = 35
DOT_EDGE_LW = 0.5
CAPSIZE     = 4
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
    rep  = int(core.split("_")[-1])
    cond = core.replace(bait_prefix, "")
    cond = "_".join(cond.split("_")[:-1])
    return cond, rep


def build_long(protein_tsv: str, bait_prefix: str):
    df   = pd.read_csv(protein_tsv, sep="\t")
    data = df[~df["Gene"].isna()].copy()
    data["Gene_clean"] = data["Gene"].astype(str)
    if "Protein Probability" in data.columns:
        data = data.sort_values("Protein Probability", ascending=False).drop_duplicates("Gene_clean")
    sample_cols = [c for c in data.columns
                   if c.endswith("MaxLFQ Intensity") and c.startswith(bait_prefix)]
    if not sample_cols:
        raise ValueError(f"No MaxLFQ columns found with prefix: {bait_prefix}")
    long = data.melt(id_vars=["Gene_clean"], value_vars=sample_cols,
                     var_name="sample", value_name="MaxLFQ")
    long["MaxLFQ"] = pd.to_numeric(long["MaxLFQ"], errors="coerce")
    long[["condition", "replicate"]] = long["sample"].apply(
        lambda s: pd.Series(parse_cond_rep(s, bait_prefix)))
    long = long[long["condition"].isin(COND_ORDER)].copy()
    long["condition"] = pd.Categorical(long["condition"], categories=COND_ORDER, ordered=True)
    return long


def compute_rpn1_rep_metrics(rpn1_tsv: str, go_csv: str, bait_prefix: str = "RPN1_PD_"):
    go   = pd.read_csv(go_csv)
    long = build_long(rpn1_tsv, bait_prefix)
    genes_set = set(long["Gene_clean"].unique())

    rp_genes    = [g for g in load_group_genes(go, "RP")    if g in genes_set]
    cp_genes    = [g for g in load_group_genes(go, "CP")    if g in genes_set]
    psmd5_genes = [g for g in load_group_genes(go, "PSMD5") if g in genes_set]
    txnl1_genes = [g for g in load_group_genes(go, "TXNL1") if g in genes_set]

    def grp_mean(genes, name):
        return (long[long["Gene_clean"].isin(genes)]
                .groupby(["condition", "replicate"], observed=GROUPBY_OBSERVED)["MaxLFQ"]
                .apply(mean_pos).rename(name).reset_index())

    rep = grp_mean(rp_genes, "RP_mean").merge(
          grp_mean(cp_genes, "CP_mean"), on=["condition", "replicate"], how="outer")
    if psmd5_genes:
        rep = rep.merge(grp_mean(psmd5_genes, "PSMD5"), on=["condition", "replicate"], how="left")
    if txnl1_genes:
        rep = rep.merge(grp_mean(txnl1_genes, "TXNL1"), on=["condition", "replicate"], how="left")

    rep["condition"] = pd.Categorical(rep["condition"], categories=COND_ORDER, ordered=True)
    rep = rep.sort_values(["condition", "replicate"]).reset_index(drop=True)

    denom = rep["RP_mean"]
    rep["RP_pct_of_RP"] = 100.0 * (rep["RP_mean"] + EPS) / (denom + EPS)
    rep["CP_pct_of_RP"] = 100.0 * (rep["CP_mean"] + EPS) / (denom + EPS)
    if "PSMD5" in rep.columns:
        rep["PSMD5_pct_of_RP"] = 100.0 * (rep["PSMD5"] + EPS) / (denom + EPS)
    if "TXNL1" in rep.columns:
        rep["TXNL1_pct_of_RP"] = 100.0 * (rep["TXNL1"] + EPS) / (denom + EPS)
    return rep


def summarize(rep: pd.DataFrame, col: str):
    return (rep.groupby("condition", observed=GROUPBY_OBSERVED)[col]
               .agg(["mean", "std", "count"])
               .reindex(COND_ORDER).reset_index())


def fmt_pval(p: float) -> str:
    """Stars + numeric p-value; uses scientific notation below 0.001."""
    if   p < 0.001: stars, pstr = "***", f"p={p:.2e}"
    elif p < 0.01:  stars, pstr = "**",  f"p={p:.3f}"
    elif p < 0.05:  stars, pstr = "*",   f"p={p:.3f}"
    else:           stars, pstr = "ns",  f"p={p:.3f}"
    return f"{stars} {pstr}"


def add_bracket(ax, x1, x2, y, h, label, color="black", fontsize=7.5):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=0.8, color=color)
    ax.text((x1 + x2) / 2, y + h * 1.1, label,
            ha="center", va="bottom", fontsize=fontsize, color=color)


def bar_with_dots(ax, rep, metrics, title):
    x       = np.arange(len(COND_ORDER))
    k       = len(metrics)
    w       = 0.20 if k <= 3 else 0.16
    offsets = (np.arange(k) - (k - 1) / 2.0) * w
    rng     = np.random.default_rng(0)

    bar_tops = {}  # (metric_idx, cond_idx) -> mean + sd

    for i, (col, lbl, color) in enumerate(metrics):
        summ  = summarize(rep, col)
        means = summ["mean"].astype(float).values
        sds   = summ["std"].astype(float).fillna(0).values
        pos   = x + offsets[i]

        ax.bar(pos, means, width=w * 0.85, yerr=sds, capsize=CAPSIZE,
               color=color, alpha=0.35, edgecolor=color, label=lbl)

        for j, c in enumerate(COND_ORDER):
            bar_tops[(i, j)] = means[j] + sds[j]
            y_vals = rep.loc[rep["condition"] == c, col].dropna().astype(float).values
            if not len(y_vals):
                continue
            jitter = (rng.random(len(y_vals)) - 0.5) * (w * 0.35)
            ax.scatter(pos[j] + jitter, y_vals, s=DOT_SIZE, marker="o",
                       facecolors=color, edgecolors="k", linewidths=DOT_EDGE_LW, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(COND_LABELS, fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.set_ylabel("Percent of RP (replicate-wise)", fontsize=12)
    ax.axhline(100, linewidth=1, color="k", alpha=0.6)

    # ---- t-test brackets for all three pairs per metric ----
    ctrl_idx = COND_ORDER.index("Ctrl")
    fl_idx   = COND_ORDER.index("PSMD5FL_OE")
    ct_idx   = COND_ORDER.index("PSMD5CT_OE")

    # level 0 = lowest bracket (Ctrl–FL), 1 = Ctrl–CT, 2 = FL–CT (widest/highest)
    pairs = [
        (ctrl_idx, fl_idx),
        (ctrl_idx, ct_idx),
        (fl_idx,   ct_idx),
    ]

    for i, (col, lbl, color) in enumerate(metrics):
        pos = x + offsets[i]

        group_vals = {
            ctrl_idx: rep.loc[rep["condition"] == "Ctrl",       col].dropna().astype(float).values,
            fl_idx:   rep.loc[rep["condition"] == "PSMD5FL_OE", col].dropna().astype(float).values,
            ct_idx:   rep.loc[rep["condition"] == "PSMD5CT_OE", col].dropna().astype(float).values,
        }

        for level, (a_idx, b_idx) in enumerate(pairs):
            a_vals, b_vals = group_vals[a_idx], group_vals[b_idx]
            if len(a_vals) < 2 or len(b_vals) < 2:
                continue

            _, pval = stats.ttest_ind(a_vals, b_vals, equal_var=True)

            top_relevant = max(bar_tops.get((i, a_idx), 0),
                               bar_tops.get((i, b_idx), 0))
            base_gap   = top_relevant * 0.06 + 1.5
            level_step = top_relevant * 0.12 + 4.0
            y_bracket  = top_relevant + base_gap + level * level_step
            h_bracket  = top_relevant * 0.02 + 0.4

            add_bracket(ax, pos[a_idx], pos[b_idx],
                        y_bracket, h_bracket, fmt_pval(pval),
                        color=color, fontsize=7.5)


def main():
    rep = compute_rpn1_rep_metrics(RPN1_TSV, GO_CSV, bait_prefix="RPN1_PD_")

    metrics = [("CP_pct_of_RP", "CP (% of RP)", COLORS["CP"])]
    if "PSMD5_pct_of_RP" in rep.columns:
        metrics.append(("PSMD5_pct_of_RP", "PSMD5 (% of RP)", COLORS["PSMD5"]))
    if "TXNL1_pct_of_RP" in rep.columns:
        metrics.append(("TXNL1_pct_of_RP", "TXNL1 (% of RP)", COLORS["TXNL1"]))

    fig, ax = plt.subplots(1, 1, figsize=(7.2, 6.8))   # taller for 3 bracket tiers
    bar_with_dots(ax, rep, metrics, title="RPN1-PD (baseline = RP)")

    all_cols = [m[0] for m in metrics] + ["RP_pct_of_RP"]
    vals = np.concatenate([rep[c].dropna().astype(float).values
                           for c in all_cols if c in rep.columns])
    ymax = max(130, float(np.nanmax(vals)) * 1.75)
    ax.set_ylim(0, ymax)

    ax.legend(frameon=True, loc="upper right")
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=300)
    plt.savefig(OUT_SVG)
    plt.close()
    print("Saved:", OUT_PNG, OUT_SVG)
    print(rep)


if __name__ == "__main__":
    main()
