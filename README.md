# Native proteasome PhIX-MS — quantification and figure scripts

Analysis and plotting scripts for the manuscript:

> **Structures of dynamic interactors at native proteasomes by PhIX-MS and cryo-electron microscopy**

This repository contains the Python scripts used to quantify proteasome
subcomplex composition from affinity-purification mass spectrometry (AP-MS)
data and to generate the corresponding figure panels, together with the
proteasome activity-assay plot. Each script is named after the figure panel
it produces.

---

## Contents

| Script | Figure panel | What it does |
|---|---|---|
| `scripts/Figure5C.py`  | Figure 5C  | Chymotrypsin-like proteasome activity assay (RLU). Mean ± SD bar plot with individual replicates overlaid; pairwise Student's *t*-tests with significance brackets. |
| `scripts/Figure5D.py`  | Figure 5D  | PSMB4 (20S core particle, CP, bait) AP-MS. 19S regulatory particle (RP) abundance expressed as a percentage of CP per replicate; pairwise Student's *t*-tests. |
| `scripts/FigureS8A.py` | Figure S8A | RPN1 (19S RP bait) AP-MS. CP, PSMD5, and TXNL1 abundance expressed as a percentage of RP per replicate; pairwise Student's *t*-tests. |
| `scripts/FigureS8B.py` | Figure S8B | RPN1 AP-MS. Per-subunit MaxLFQ abundance normalized to the condition-wise mean RP signal, shown as box plots with per-subunit dot-and-line traces on a log scale (RP and CP groups; RPT subunits and RPN1/PSMD2 highlighted); pairwise Student's *t*-tests. |

Conditions throughout: **Ctrl** (empty-vector control), **FL** (full-length
PSMD5 overexpression), **CT** (C-terminal PSMD5 / PSMD5ΔN overexpression).

---

## Input data

These scripts expect the following input files in the working directory
(edit the paths at the top of each script as needed):

- **`*_PD_combined_protein.tsv`** — FragPipe `combined_protein.tsv` output for
  each bait pulldown (`PSMB4_PD_combined_protein.tsv`, `RPN1_PD_combined_protein.tsv`).
  Quantification uses the `MaxLFQ Intensity` columns; sample columns are named
  `<BAIT_PREFIX><condition>_<replicate> MaxLFQ Intensity`.
- **`Proteasome_complex_GO_only_proteasome.csv`** — curated proteasome-subunit
  classification table with columns `RP`, `CP`, `PSMD5`, and `TXNL1` listing the
  gene symbols assigned to each module.
- **`Proteasome_activity_assay_chymotrypsin-like_HA-PSMD5-OX.csv`** — activity
  assay table with replicate rows and columns `Control`, `HA-PSMD5-FL OX`,
  `HA-PSMD5ΔCT-OX` (used by `Figure5C.py`).

The underlying mass spectrometry data are available at ProteomeXchange/PRIDE
(accession[s]: PXD066535 and PXD076795; see the manuscript's Data availability statement).

---

## Quantification summary

For the AP-MS scripts, MaxLFQ intensities from `combined_protein.tsv` are used.
Where multiple protein groups map to one gene symbol, the entry with the highest
protein probability is kept. Proteasome subunits are assigned to functional
modules (RP, CP, PSMD5, TXNL1) using the GO-derived classification table. For
each condition and replicate, a module-level value is computed as the mean of
positive (non-zero) MaxLFQ intensities of its subunits; zero/missing values are
excluded. Ratios are formed after adding a pseudocount of 1 to numerator and
denominator. Group comparisons use two-sample, two-sided Student's *t*-tests
(`scipy.stats.ttest_ind`, `equal_var=True`); significance is shown as
\* *p* < 0.05, \*\* *p* < 0.01, \*\*\* *p* < 0.001, ns *p* ≥ 0.05.

---

## Requirements

- Python ≥ 3.9
- See [`requirements.txt`](requirements.txt) (`pandas`, `numpy`, `scipy`, `matplotlib`)

Install:

```bash
pip install -r requirements.txt
```

## Usage

Place the required input files in the same directory (or edit the path
variables at the top of each script), then run, e.g.:

```bash
python scripts/Figure5D.py
```

Each script writes publication-ready figures (PNG/SVG, and PDF where noted) and
prints the computed values and *t*-test p-values to the terminal.

---

## Citation

If you use this code, please cite the manuscript above and this archived
repository (Zenodo DOI: 10.5281/zenodo.20707940).

## License

[MIT License](LICENSE).
