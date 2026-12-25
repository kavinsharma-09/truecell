# TrueCell

**An independent benchmark for single-cell AI foundation models, measured against an honest classical baseline on real data.**

Dozens of single-cell foundation models now exist, and there is no neutral way to know whether they actually help on a given task. TrueCell scores them against a plain PCA baseline on real labeled cells, and it surfaces *when* they help and when they don't.

---

## Headline finding: the foundation-model advantage is a low-data phenomenon

Across **7 human tissues** and **two foundation-model families from two different labs** (scGPT and Geneformer), the advantage of a single-cell foundation model over a plain PCA baseline, for zero-shot cell-type annotation, **decays monotonically as labeled data grows, and crosses into negative once data is plentiful.**

![Crossover: foundation-model advantage vs training size](crossover.png)

Mean accuracy advantage over the PCA baseline (mean ± std over **3 seeds × 7 human tissues**: pbmc68k, pbmc3k, pancreas, heart, liver, kidney, lung):

| training cells | scGPT (human) | scGPT (blood) | Geneformer |
|---:|---:|---:|---:|
| 150 | **+0.183 ± 0.079** | +0.166 ± 0.092 | +0.104 ± 0.116 |
| 300 | +0.107 ± 0.083 | +0.067 ± 0.111 | −0.012 ± 0.101 |
| 600 | +0.052 ± 0.052 | −0.003 ± 0.082 | −0.035 ± 0.064 |
| 1200 | +0.021 ± 0.030 | −0.029 ± 0.065 | −0.033 ± 0.048 |
| ~2500 (full) | +0.012 ± 0.020 | −0.034 ± 0.054 | −0.033 ± 0.048 |

Every curve shows the same direction: a real advantage when labeled cells are scarce, decaying monotonically and reaching zero or negative as data grows. The advantage is **largest and statistically clearest for scGPT (human) at ≤300 cells** (mean well above the spread); for the blood-specialized and Geneformer models the low-data advantage is real on average but higher-variance, and both cross into slightly negative at scale. A tissue-mismatched model (scGPT trained on blood, tested mostly off-tissue) crosses fastest. This is consistent with, and sharpens, findings in the peer-reviewed literature.

**Takeaway for practitioners:** with a few hundred labeled cells, a foundation model (scGPT especially) is worth trying. By ~1,000+ cells, a 2008-era PCA baseline reliably matches or beats every model tested, at a tiny fraction of the cost.

*Framing: **zero-shot** embeddings (no fine-tuning), the common off-the-shelf use. Three eval seeds; the low-data variance is inherent (few cells per type) and would tighten with more tissues.*

## How it works

For each dataset, every cell is embedded once by each model. A kNN classifier (k=15) is trained on a stratified split at several training sizes and scored on held-out cells. The classical PCA baseline is **refit at every size**, so the comparison is fair. Datasets are pulled from CELLxGENE Census (standardized cell-type ontology) plus two built-in pbmc datasets; raw counts in, major cell types only.

## Reproduce it

```bash
# 1. data: pull labeled human tissues from CELLxGENE Census
conda create -n tcdata python=3.11 -y && conda activate tcdata
pip install cellxgene-census scanpy matplotlib
python get_datasets.py                 # -> data/*.h5ad

# 2. scGPT size-sweep (its own pinned env; see below)
conda activate scgpt
python -m truecell.run_sizesweep       # -> sizesweep_results.csv

# 3. Geneformer size-sweep
conda activate geneformer
python -m truecell.run_sizesweep_gf    # -> sizesweep_geneformer.csv

# 4. figure
conda activate tcdata
python plot_crossover.py               # -> crossover.png
```

Foundation-model environments are version-sensitive; the exact pins that work on Apple Silicon / Python 3.10 are in the scripts' headers (scGPT: `torch==2.3.0` + `torchtext==0.18.0`; Geneformer: `transformers==4.46.3` + `tokenizers==0.20.3` + `huggingface-hub==0.26.5` + `datasets==3.1.0`).

## What's here

- `get_datasets.py` — pull labeled human tissues from CELLxGENE Census
- `run_sizesweep.py` / `run_sizesweep_gf.py` — the size-sweep for scGPT / Geneformer
- `plot_crossover.py` — the crossover figure
- `truecell/engine.py`, `truecell/tasks.py` — preprocessing, models, scoring
- `run_scgpt.py` / `run_geneformer.py` — single-size multi-dataset benchmarks
- `app.py` — self-serve web app: upload a `.h5ad`, get a trust report

## Models and data

- Models: scGPT (whole-human, blood), Geneformer V2-104M, vs a PCA baseline and raw genes.
- Data: CELLxGENE Census human tissues (pancreas, heart, liver, kidney, lung) + pbmc68k, pbmc3k.

## Honest limitations

Zero-shot only (no fine-tuning); cell-type annotation only (one task); 7 datasets; 3 eval seeds; CELLxGENE's coarsened major cell types; the low-data advantage is high-variance (few cells per type). Each is a clear next step, not a hidden caveat.

## License

MIT — see [LICENSE](LICENSE).

---
Built by Kavin Sharma. Contributions and model submissions welcome.
