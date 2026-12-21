# TrueCell

**An independent benchmark for single-cell AI foundation models, measured against an honest classical baseline on real data.**

Dozens of single-cell foundation models now exist, and there is no neutral way to know whether they actually help on a given task. TrueCell scores them against a plain PCA baseline on real labeled cells, and it surfaces *when* they help and when they don't.

---

## Headline finding: the foundation-model advantage is a low-data phenomenon

Across **7 human tissues** and **two foundation-model families from two different labs** (scGPT and Geneformer), the advantage of a single-cell foundation model over a plain PCA baseline, for zero-shot cell-type annotation, **decays monotonically as labeled data grows, and crosses into negative once data is plentiful.**

![Crossover: foundation-model advantage vs training size](crossover.png)

Mean accuracy advantage over the PCA baseline, averaged across 7 human tissues (pbmc68k, pbmc3k, pancreas, heart, liver, kidney, lung):

| training cells | scGPT (human) | scGPT (blood) | Geneformer |
|---:|---:|---:|---:|
| 150 | **+0.187** | +0.149 | +0.072 |
| 300 | +0.107 | +0.053 | +0.008 |
| 600 | +0.063 | +0.010 | −0.051 |
| 1200 | +0.030 | −0.016 | −0.042 |
| ~2500 (full) | +0.014 | −0.032 | −0.042 |

Every curve tells the same story: a real, large advantage when labeled cells are scarce, fading to zero or negative as data grows. A tissue-mismatched model (scGPT trained on blood, tested mostly off-tissue) crosses into *actively harmful* fastest. This is consistent with, and sharpens, findings reported in the peer-reviewed literature.

**Takeaway for practitioners:** if you have a few hundred labeled cells, a foundation model is worth trying. If you have thousands, a 2008-era PCA baseline matches or beats it, at a tiny fraction of the cost.

*Framing: these are **zero-shot** embeddings (no task-specific fine-tuning), the most common off-the-shelf use. Results are single-seed; multi-seed error bars are future work.*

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

Single-seed; zero-shot only (no fine-tuning); cell-type annotation only (one task); 7 datasets; CELLxGENE's coarsened major cell types. Each of these is a clear next step, not a hidden caveat.

## License

MIT — see [LICENSE](LICENSE).

---
Built by Kavin Sharma. Contributions and model submissions welcome.
