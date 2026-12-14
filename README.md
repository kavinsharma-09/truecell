# TrueCell

**An independent benchmark that tells you whether a biological AI model is actually worth trusting on your data — measured against an honest classical baseline.**

Dozens of single-cell foundation models now exist, and there is no neutral way to know which ones actually work on a given dataset. TrueCell scores any model against a plain PCA baseline on real labeled cells and flags the ones that don't beat it.

> **Core finding:** run zero-shot on real human immune cells (`pbmc68k_reduced`, 700 cells, 10 cell types), **three leading single-cell foundation models fail to beat a decades-old PCA baseline** at cell-type annotation. Capability is not reliability.

## Results (real data, zero-shot)

| Model | Type | Accuracy | Macro-F1 | vs baseline | Verdict |
|---|---|---:|---:|---:|---|
| PCA baseline | classical | **0.810** | 0.632 | — | baseline |
| scGPT (blood) | foundation | 0.810 | 0.657 | +0.0 | no advantage |
| Geneformer (V2-104M) | foundation | 0.790 | 0.610 | −2.0 pts | do not trust |
| scGPT (whole-human) | foundation | 0.786 | 0.609 | −2.4 pts | do not trust |
| Raw genes | none | 0.643 | 0.372 | −16.7 pts | do not trust |

Only the blood-specialized scGPT even ties the baseline (and only edges ahead on balanced F1). Two labs, two architectures — none clearly beats a classical method. This reproduces findings reported in the peer-reviewed literature.

*Framing: these are **zero-shot** embeddings (no task-specific fine-tuning), the most common way these models are used off the shelf. Fine-tuning can change results; a mature TrueCell benchmarks both.*

### Generalization: the result holds across datasets

Not specific to one dataset. Benchmarked zero-shot across two independent human PBMC datasets:

| Dataset | cells | best foundation model (acc) | PCA baseline (acc) |
|---|---:|---|---:|
| pbmc68k_reduced | 700 | scGPT blood — 0.800 | **0.810** |
| pbmc3k_processed | 2,638 | scGPT blood — 0.941 | **0.942** |

**Across both datasets, 0 of 4 foundation-model runs beat the PCA baseline on accuracy** (the best only tie). Reproduce with `python -m truecell.run_scgpt`.

## What's here

- `truecell/engine.py` — preprocess, models, benchmark, trust report (shared core)
- `truecell/tasks.py` — the cell-type annotation scoring task (kNN, held-out)
- `truecell/run.py` — synthetic demo (`python -m truecell.run`)
- `real_benchmark.py` — benchmark on real labeled cells (baselines + a learned autoencoder)
- `run_scgpt.py` — benchmark real **scGPT** checkpoints
- `run_geneformer.py` — benchmark real **Geneformer** models
- `app.py` — self-serve web app: upload a `.h5ad`, get a trust report
- `gen_leaderboard.py` — build the public leaderboard data

## Quick start (baselines + web app)

```bash
pip install numpy scikit-learn scanpy flask anndata
python -m truecell.real_benchmark      # real cells, baselines + learned model
python -m truecell.app                 # web app at http://127.0.0.1:5000
```

## Reproducing the foundation-model results

These models have heavy, conflicting dependencies, so each gets its own conda environment. (This is the part that's genuinely fiddly; the exact pins below are what work on Apple Silicon / Python 3.10.)

### scGPT

```bash
conda create -n scgpt python=3.10 -y && conda activate scgpt
pip install "scgpt==0.2.4" "scanpy==1.9.3" "numpy<2.0" "pandas<2.0" ipython gdown
pip install "torch==2.3.0" "torchtext==0.18.0"   # matched pair, required
# download a checkpoint into models/<name>/ (whole-human recommended):
#   https://github.com/bowang-lab/scGPT#pretrained-scgpt-model-zoo
python -m truecell.run_scgpt           # scores every checkpoint in models/
```

### Geneformer

```bash
conda create -n geneformer python=3.10 -y && conda activate geneformer
conda install -c conda-forge git-lfs -y && git lfs install
git clone https://huggingface.co/ctheodoris/Geneformer ~/Desktop/Geneformer
cd ~/Desktop/Geneformer && pip install .
pip install "transformers==4.46.3" "tokenizers==0.20.3" "huggingface-hub==0.26.5" "datasets==3.1.0"
python -m truecell.run_geneformer
```

`run_geneformer.py` includes a CPU shim (Geneformer hardcodes CUDA) so it runs on a laptop without a GPU.

> Run scripts with `python -m truecell.<name>` from the folder that *contains* this repo.

## Roadmap

- [x] Real-data benchmark with a classical baseline
- [x] Real scGPT (whole-human, blood) and Geneformer scored zero-shot
- [x] Self-serve upload app
- [ ] More tasks (batch integration, out-of-distribution robustness)
- [ ] Fine-tuned (not just zero-shot) evaluation
- [ ] Public leaderboard + "submit your model"

## License

MIT — see [LICENSE](LICENSE).

---
Built by Kavin Sharma. Contributions and model submissions welcome.
