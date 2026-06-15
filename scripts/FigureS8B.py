#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# =========================
# EDIT THESE SETTINGS
# =========================
PROTEIN_TSV = "RPN1_PD_combined_protein.tsv"
GO_CSV      = "Proteasome_complex_GO_only_proteasome.csv"

BAIT_PREFIX = "RPN1_PD_"

COND_ORDER  = ["Ctrl", "PSMD5FL_OE", "PSMD5CT_OE"]
COND_LABELS = ["Ctrl", "FL", "CT"]

OUT_PNG = "RPN1PD_subunitMeans_box_dotline_colors_v5.png"
OUT_SVG = "RPN1PD_subunitMeans_box_dotline_colors_v5.svg"

DOT_SIZE    = 20
DOT_EDGE_LW = 0.25
LINE_ALPHA  = 0.35
LINE_LW     = 0.8

EPS              = 1.0
GROUPBY_OBSERVED = True

COLORS = {
    "CP":  "#4B0082",
    "RP":  "#1f77b4",
}

# Highlighted individual genes within the RP group
# Adjust names to match your data's Gene column
RPT_GENES      = ["PSMC1", "PSMC2", "PSMC3", "PSMC4", "PSMC5", "PSMC6"]
RPN1_HIGHLIGHT = "PSMD2"

HIGHLIGHT_COLORS = {
    "RPT":  "#FF6600",   # orange
    "RPN1": "#CC0000",   # red
}

YMIN_FLOOR = 1e-4
# =========================


def parse_cond_rep(colname: str, bait_prefix: str):
    core = colname.replace(" MaxLFQ Intensity", "")
    rep  = int(core.split("_")[-1])
    cond = core.replace(bait_prefix, "")
    cond = "_".join(cond.split("_")[:-1])
    return cond, rep


def mean_pos(x: pd.Series) -> float:
    x = pd.to_numeric(x, errors="coerce")
    x = x[x > 0]
    return float(np.nanmean(x)) if len(x) else np.nan


def load_group_genes(go: pd.DataFrame, group: str):
    if group not in go.columns:
        return []
    return sorted(set(go[group].dropna().astype(str)))


def fmt_pval(p: float) -> str:
    if   p < 0.001: stars, pstr = "***", f"p={p:.2e}"
    elif p < 0.01:  stars, pstr = "**",  f"p={p:.3f}"
    elif p < 0.05:  stars, pstr = "*",   f"p={p:.3f}"
    else:           stars, pstr = "ns",  f"p={p:.3f}"
    return f"{stars} {pstr}"


def add_bracket_log(ax, x1, x2, y, h_factor, label, color="black", fontsize=7.5):
    y_top = y * h_factor
    ax.plot([x1, x1, x2, x2], [y, y_top, y_top, y], lw=0.8, color=color)
    ax.text((x1 + x2) / 2, y_top * 1.05, label,
            ha="center", va="bottom", fontsize=fontsize, color=color)


def compute_rpn1_long_and_baseline(protein_tsv: str, go_csv: str):
    df = pd.read_csv(protein_tsv, sep="\t")
    go = pd.read_csv(go_csv)

    rp_genes = set(load_group_genes(go, "RP"))
    cp_genes = set(load_group_genes(go, "CP"))

    data = df.dropna(subset=["Gene"]).copy()
    data["Gene_clean"] = data["Gene"].astype(str)
    if "Protein Probability" in data.columns:
        data = data.sort_values("Protein Probability", ascending=False).drop_duplicates("Gene_clean")

    genes_set  = set(data["Gene_clean"])
    rp_present = {g for g in rp_genes if g in genes_set}
    cp_present = {g for g in cp_genes if g in genes_set}

    sample_cols = [c for c in data.columns
                   if c.endswith("MaxLFQ Intensity") and c.startswith(BAIT_PREFIX)]
    if not sample_cols:
        raise ValueError(f"No MaxLFQ columns found starting with '{BAIT_PREFIX}'")

    sub  = data[data["Gene_clean"].isin(rp_present | cp_present)].copy()
    long = sub.melt(id_vars=["Gene_clean"], value_vars=sample_cols,
                    var_name="sample", value_name="MaxLFQ")
    long["MaxLFQ"] = pd.to_numeric(long["MaxLFQ"], errors="coerce")
    long[["condition", "replicate"]] = long["sample"].apply(
        lambda s: pd.Series(parse_cond_rep(s, BAIT_PREFIX)))
    long = long[long["condition"].isin(COND_ORDER)].copy()
    long["condition"] = pd.Categorical(long["condition"], categories=COND_ORDER, ordered=True)

    rp_rep = (long[long["Gene_clean"].isin(rp_present)]
              .groupby(["condition", "replicate"], observed=GROUPBY_OBSERVED)["MaxLFQ"]
              .apply(mean_pos).rename("RP_mean").reset_index())
    baseline = (rp_rep.groupby("condition", observed=GROUPBY_OBSERVED)["RP_mean"]
                .mean().rename("baseline_condition_mean").reset_index())

    return long, baseline, rp_present, cp_present


def plot_subunitMeans_box_dotline(
    ax, long, baseline, rp_genes, cp_genes,
    title, cond_order, cond_labels,
    dot_size=20, edge_lw=0.25, line_alpha=0.35, line_lw=0.8,
):
    df = long.merge(baseline, on="condition", how="left").copy()
    df["norm"] = ((df["MaxLFQ"].astype(float) + EPS) /
                  (df["baseline_condition_mean"].astype(float) + EPS))

    gene_cond_mean = (df.groupby(["Gene_clean", "condition"], observed=GROUPBY_OBSERVED)["norm"]
                        .mean().reset_index())

    rp_mean = gene_cond_mean[gene_cond_mean["Gene_clean"].isin(rp_genes)].copy()
    cp_mean = gene_cond_mean[gene_cond_mean["Gene_clean"].isin(cp_genes)].copy()

    # Split RP into highlighted sub-groups
    rpt_present  = {g for g in RPT_GENES if g in rp_genes}
    rpn1_present = {RPN1_HIGHLIGHT} & rp_genes
    other_rp     = rp_genes - rpt_present - rpn1_present

    rpt_mean   = rp_mean[rp_mean["Gene_clean"].isin(rpt_present)].copy()
    rpn1_mean  = rp_mean[rp_mean["Gene_clean"].isin(rpn1_present)].copy()
    other_mean = rp_mean[rp_mean["Gene_clean"].isin(other_rp)].copy()

    rp_dat = [rp_mean.loc[rp_mean["condition"] == c, "norm"].dropna().values for c in cond_order]
    cp_dat = [cp_mean.loc[cp_mean["condition"] == c, "norm"].dropna().values for c in cond_order]

    x = np.arange(len(cond_order))
    w = 0.18

    pos_rp = x - 0.5 * w
    pos_cp = x + 0.5 * w

    bp_rp = ax.boxplot(rp_dat, positions=pos_rp, widths=w*0.9, showfliers=False, patch_artist=True)
    bp_cp = ax.boxplot(cp_dat, positions=pos_cp, widths=w*0.9, showfliers=False, patch_artist=True)

    def style_box(bp, color):
        for b in bp["boxes"]:
            b.set_facecolor(color); b.set_alpha(0.25); b.set_edgecolor(color)
        for key in ("whiskers", "caps", "medians"):
            for item in bp[key]:
                item.set_color(color)

    style_box(bp_rp, COLORS["RP"])
    style_box(bp_cp, COLORS["CP"])

    rng = np.random.default_rng(0)

    def scatter_and_connect(d, positions, color, jitter=True):
        for j, c in enumerate(cond_order):
            y = d.loc[d["condition"] == c, "norm"].astype(float).values
            if len(y):
                xs = (np.full(len(y), positions[j]) +
                      ((rng.random(len(y)) - 0.5) * 0.02 if jitter else 0))
                ax.scatter(xs, y, marker="o", s=dot_size,
                           facecolors=color, edgecolors="k", linewidths=edge_lw, zorder=3)
        for gene, gdf in d.groupby("Gene_clean"):
            gdf   = gdf.set_index("condition").reindex(cond_order)
            yline = gdf["norm"].astype(float).values
            if np.any(np.isnan(yline)):
                continue
            ax.plot(positions, yline, linewidth=line_lw, alpha=line_alpha, color=color)

    # RP: other subunits first (bottom layer), then highlighted on top
    scatter_and_connect(other_mean, pos_rp, COLORS["RP"],              jitter=True)
    scatter_and_connect(rpt_mean,   pos_rp, HIGHLIGHT_COLORS["RPT"],   jitter=True)
    scatter_and_connect(rpn1_mean,  pos_rp, HIGHLIGHT_COLORS["RPN1"],  jitter=True)
    scatter_and_connect(cp_mean,    pos_cp, COLORS["CP"],               jitter=True)

    ax.axhline(1, linewidth=1, color="k", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(cond_labels, fontsize=12)
    ax.set_title(title, fontsize=13)

    # ---- t-test brackets: all three pairs for RP and CP ----
    ctrl_idx = cond_order.index("Ctrl")
    fl_idx   = cond_order.index("PSMD5FL_OE")
    ct_idx   = cond_order.index("PSMD5CT_OE")

    pairs = [
        (ctrl_idx, fl_idx),
        (ctrl_idx, ct_idx),
        (fl_idx,   ct_idx),
    ]

    all_vals = gene_cond_mean["norm"].astype(float).dropna().values
    all_vals = all_vals[all_vals > 0]
    global_max = float(np.max(all_vals)) if len(all_vals) else 1.0

    group_info = [
        (rp_mean, pos_rp, COLORS["RP"], 1.35),
        (cp_mean, pos_cp, COLORS["CP"], 1.80),
    ]

    for d_mean, positions, color, band_mult in group_info:
        if d_mean.empty:
            continue

        group_vals = {}
        for idx, cname in [(ctrl_idx, "Ctrl"),
                           (fl_idx,   "PSMD5FL_OE"),
                           (ct_idx,   "PSMD5CT_OE")]:
            group_vals[idx] = (d_mean.loc[d_mean["condition"] == cname, "norm"]
                               .dropna().astype(float).values)

        for level, (a_idx, b_idx) in enumerate(pairs):
            a_vals, b_vals = group_vals[a_idx], group_vals[b_idx]
            if len(a_vals) < 2 or len(b_vals) < 2:
                continue

            _, pval = stats.ttest_ind(a_vals, b_vals, equal_var=True)

            y_bracket = global_max * band_mult * (1.20 ** level)
            add_bracket_log(ax, positions[a_idx], positions[b_idx],
                            y_bracket, h_factor=1.10,
                            label=fmt_pval(pval),
                            color=color, fontsize=7.5)

    return gene_cond_mean


def main():
    long, baseline, rp_genes, cp_genes = \
        compute_rpn1_long_and_baseline(PROTEIN_TSV, GO_CSV)

    fig, ax = plt.subplots(1, 1, figsize=(7.2, 7.2))

    gene_cond_mean = plot_subunitMeans_box_dotline(
        ax, long=long, baseline=baseline,
        rp_genes=rp_genes, cp_genes=cp_genes,
        title="RPN1-PD (baseline = condition mean of RP mean)",
        cond_order=COND_ORDER, cond_labels=COND_LABELS,
        dot_size=DOT_SIZE, edge_lw=DOT_EDGE_LW,
        line_alpha=LINE_ALPHA, line_lw=LINE_LW,
    )

    ax.set_yscale("log")
    ax.set_ylabel("Normalized subunit abundance", fontsize=12)

    vals = gene_cond_mean["norm"].astype(float).values
    vals = vals[np.isfinite(vals) & (vals > 0)]
    ymin = max(YMIN_FLOOR, float(np.min(vals)) * 0.8)
    ymax = max(1.3, float(np.max(vals))) * 4.5
    ax.set_ylim(ymin, ymax)

    ax.plot([], [], marker="o", linestyle="None", color=COLORS["RP"],             label="RP")
    ax.plot([], [], marker="o", linestyle="None", color=COLORS["CP"],             label="CP")
    ax.plot([], [], marker="o", linestyle="None", color=HIGHLIGHT_COLORS["RPT"],  label="RPT")
    ax.plot([], [], marker="o", linestyle="None", color=HIGHLIGHT_COLORS["RPN1"], label="RPN1")
    ax.legend(frameon=False, loc="upper right")

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=300)
    plt.savefig(OUT_SVG)
    plt.close()
    print("Saved:", OUT_PNG, OUT_SVG)
    print(f"RP {len(rp_genes)}  CP {len(cp_genes)}")


if __name__ == "__main__":
    main()
