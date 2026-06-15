#!/usr/bin/env python3
"""
proteasome_activity_triplicates_plot.py
───────────────────────────────────────
Create a *mean ± SD* bar plot for the Control and HA‑PSMD5‑FL OX conditions,
with individual replicate values over‑laid as star markers ("*"), **print
out the numerical mean ± SD values**, and annotate pairwise Student's t-tests.

HOW TO USE
──────────
1. Adjust `CSV_PATH` (and optionally `OUT_SVG`) below.
2. Run the script: `python proteasome_activity_triplicates_plot.py`.

Outputs
───────
• A publication‑ready SVG (`OUT_SVG`) and matching PNG.
• Mean ± SD values and pairwise t-test p-values printed to the terminal.
• A small CSV (`mean_sd_values.csv`) containing the mean and SD per condition.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# ─── User‑editable section ────────────────────────────────────────────────────
CSV_PATH = Path("Proteasome_activity_assay_chymotrypsin-like_HA-PSMD5-OX.csv")
OUT_SVG = Path("proteasome_activity_mean_sd_revision.svg")

# Pairwise comparisons to annotate: each tuple is (cond_A, cond_B).
# Names must match the CSV column headers exactly.
COMPARISONS = [
    ("Control", "HA-PSMD5-FL OX"),
    ("Control", "HA-PSMD5ΔCT-OX"),
    ("HA-PSMD5-FL OX", "HA-PSMD5ΔCT-OX"),
]
# ──────────────────────────────────────────────────────────────────────────────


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
    """
    ymin, ymax = ax.get_ylim()
    h = (ymax - ymin) * bracket_h_frac

    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.0, color="black")

    stars = pval_to_stars(p)
    p_str = f"p = {p:.3f}" if p >= 0.001 else f"p = {p:.2e}"
    ax.text(
        (x1 + x2) / 2, y + h * 1.2,
        f"{stars}\n{p_str}",
        ha="center", va="bottom",
        fontsize=fontsize,
        linespacing=1.4,
    )


# Load triplicate values
replicate_mask_col = "Unnamed: 0"  # column that holds replicate labels
try:
    df = pd.read_csv(CSV_PATH)
except FileNotFoundError as e:
    raise SystemExit(f"ERROR: Could not find {CSV_PATH}\n{e}")

replicate_rows = df[replicate_mask_col].str.contains("replicate", case=False, na=False)
reps = df.loc[replicate_rows, ["Control", "HA-PSMD5-FL OX", "HA-PSMD5ΔCT-OX"]]

if reps.shape[0] < 2:
    raise ValueError("Expected at least two replicate rows. Check the CSV labels.")

# Compute mean ± SD
mean_vals = reps.mean()
std_vals = reps.std(ddof=1)

# Save the numbers to a tiny CSV
mean_sd_df = pd.DataFrame({"mean": mean_vals, "sd": std_vals})
mean_sd_df.to_csv("mean_sd_values.csv", index_label="condition")

# Print nicely formatted values
print("\nChymotrypsin‑like proteasome activity (RLU) – mean ± SD\n" + "="*55)
for cond in mean_vals.index:
    print(f"{cond:20s}: {mean_vals[cond]:.2e} ± {std_vals[cond]:.2e}")
print("="*55 + "\n")

# Plot bar with error bars and star markers
conditions = mean_vals.index.tolist()
bar_x = np.arange(len(conditions))
bar_width = 0.6

plt.figure(figsize=(6, 6))
plt.bar(bar_x, mean_vals.values, yerr=std_vals.values, width=bar_width,
        capsize=6, edgecolor="black", alpha=0.8, label="mean ± SD")

# Overlay individual replicate points
for i, cond in enumerate(conditions):
    jitter = np.random.normal(0, 0.05, size=reps.shape[0])
    plt.scatter(np.full(reps.shape[0], bar_x[i]) + jitter, reps[cond],
                marker="*", s=100, zorder=3)

plt.xticks(bar_x, conditions, rotation=15)
plt.ylabel("Chymotrypsin‑like proteasome activity (RLU)")
plt.title("Proteasome activity assay – mean ± SD with replicates")

ax = plt.gca()

# Expand headroom so significance brackets fit above the data
data_max = float(max(reps.max().max(), (mean_vals + std_vals).max()))
ax.set_ylim(0, data_max * 1.6)

# --- Student's two-sample t-test (equal variance) + bracket annotation ---
print("Student's t-test (two-sample, two-sided, equal variance)\n" + "="*55)
bracket_positions = []
for cond_a, cond_b in COMPARISONS:
    a_vals = reps[cond_a].dropna().astype(float).values
    b_vals = reps[cond_b].dropna().astype(float).values
    if len(a_vals) < 2 or len(b_vals) < 2:
        print(f"Warning: not enough replicates for {cond_a} vs {cond_b}, skipping.")
        continue
    _, p = stats.ttest_ind(a_vals, b_vals, equal_var=True)   # Student's
    xi = conditions.index(cond_a)
    xj = conditions.index(cond_b)
    bracket_positions.append((xi, xj, p))
    print(f"{cond_a} vs {cond_b}: p = {p:.4f}  ({pval_to_stars(p)})")
print("="*55 + "\n")

# Stack brackets so they don't overlap
BRACKET_STEP_FRAC = 0.12   # each additional bracket rises by this fraction of ymax
_, ymax_now = ax.get_ylim()
for k, (xi, xj, p) in enumerate(bracket_positions):
    top_a = mean_vals.iloc[xi] + std_vals.iloc[xi]
    top_b = mean_vals.iloc[xj] + std_vals.iloc[xj]
    pts_a = reps[conditions[xi]].max()
    pts_b = reps[conditions[xj]].max()
    base = max(top_a, top_b, pts_a, pts_b) * 1.05
    bracket_y = base + k * ymax_now * BRACKET_STEP_FRAC
    draw_bracket(ax, xi, xj, bracket_y, p, bracket_h_frac=0.02, fontsize=10)

plt.tight_layout()

# Save figure
plt.savefig(OUT_SVG, transparent=True)
plt.savefig(OUT_SVG.with_suffix(".png"), dpi=300, bbox_inches="tight")
plt.close()

print(f"Plot saved to {OUT_SVG} and {OUT_SVG.with_suffix('.png')} \nValues saved to mean_sd_values.csv")
