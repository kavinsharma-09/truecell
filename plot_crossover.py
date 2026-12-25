"""Combined crossover figure: scGPT (human, blood) + Geneformer vs PCA baseline.

    conda activate tcdata
    pip install matplotlib        # if needed
    python plot_crossover.py      # writes crossover.png

Reads sizesweep_results.csv (scGPT) and, if present, sizesweep_geneformer.csv.
Plots each model's mean accuracy advantage over the baseline vs training size,
averaged across all datasets.
"""
import os
import pandas as pd
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
xpos = {"150": 150, "300": 300, "600": 600, "1200": 1200, "full": 2500}

frames = []
for fn in ["sizesweep_results.csv", "sizesweep_geneformer.csv"]:
    p = os.path.join(HERE, fn)
    if os.path.exists(p):
        frames.append(pd.read_csv(p))
df = pd.concat(frames, ignore_index=True)
df = df[df["size_target"].astype(str).isin(xpos)]
df["x"] = df["size_target"].astype(str).map(xpos)

styles = {
    "scGPT (human)": dict(color="#257de0", ls="-",  marker="o", label="scGPT (human)"),
    "scGPT (bc)":    dict(color="#f47230", ls="--", marker="^", label="scGPT (blood)"),
    "Geneformer (V2-104M)": dict(color="#00b894", ls="-", marker="s", label="Geneformer"),
}

plt.figure(figsize=(7, 4.6))
for model, st in styles.items():
    g = df[df["model"] == model]
    if len(g) == 0:
        continue
    grp = g.groupby("x")["delta_vs_baseline"]
    m = grp.mean().sort_index()
    sd = grp.std().reindex(m.index).fillna(0.0)
    plt.errorbar(m.index, m.values, yerr=sd.values, linewidth=2, color=st["color"],
                 ls=st["ls"], marker=st["marker"], label=st["label"],
                 capsize=3, elinewidth=1)

plt.axhline(0, color="#888", lw=1.5, ls=":", label="no advantage (baseline)")
plt.xscale("log")
plt.xticks(sorted(xpos.values()), [str(v) for v in sorted(xpos.values())])
plt.xlabel("training cells (log scale)")
plt.ylabel("accuracy advantage over PCA baseline")
plt.title("Single-cell foundation-model advantage is a low-data phenomenon\n"
          "two architectures, two labs, mean over 7 human tissues")
plt.legend(frameon=False, fontsize=9)
plt.grid(True, alpha=0.25)
plt.tight_layout()
out = os.path.join(HERE, "crossover.png")
plt.savefig(out, dpi=200)
print("saved", out)
