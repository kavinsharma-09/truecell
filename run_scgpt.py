"""Benchmark the REAL scGPT foundation model on real cells, against the baseline.

Run from your Desktop (the folder that contains the `truecell` folder), inside
the scgpt conda env:

    conda activate scgpt
    python -m truecell.run_scgpt

Place this file inside the `truecell` folder (next to tasks.py, engine.py).
The scGPT model must be at  truecell/models/scGPT_human/  (best_model.pt, args.json, vocab.json).
"""
import os, warnings
import numpy as np
import scanpy as sc
import anndata as ad

# macOS fix: scGPT calls os.sched_getaffinity (Linux-only) to decide how many
# background worker processes to use. Returning an empty set makes it use 0
# workers (single-process), which avoids a Mac multiprocessing/pickling crash.
os.sched_getaffinity = lambda pid=0: set()

# quiet the noisy (harmless) deprecation spam
warnings.filterwarnings("ignore")
try:
    import torchtext; torchtext.disable_torchtext_deprecation_warning()
except Exception:
    pass

from truecell.tasks import annotation_task
from truecell.engine import PCABaseline, RawGenes
from scgpt.tasks import embed_data

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_ROOT = os.path.join(HERE, "models")


def find_models():
    """Every subfolder of models/ that holds a scGPT checkpoint gets benchmarked."""
    found = []
    if os.path.isdir(MODELS_ROOT):
        for name in sorted(os.listdir(MODELS_ROOT)):
            d = os.path.join(MODELS_ROOT, name)
            if os.path.isfile(os.path.join(d, "best_model.pt")):
                label = "scGPT (" + name.replace("scGPT_", "").replace("scGPT-", "") + ")"
                found.append((label, d))
    return found


def scgpt_embedding(sc_adata, model_dir):
    embedded = embed_data(
        sc_adata, model_dir, gene_col="gene_name", device="cpu",
        use_fast_transformer=False, return_new_adata=True, batch_size=32,
    )
    if "X_scGPT" in getattr(embedded, "obsm", {}):
        return np.asarray(embedded.obsm["X_scGPT"])
    return np.asarray(embedded.X)


def rmse_free_report(results, baseline="PCA baseline (classical)"):
    base = results[baseline]["accuracy"]
    print("\n" + "=" * 60)
    print("TRUECELL TRUST REPORT  —  real scGPT vs baseline")
    print("=" * 60)
    print(f"{'Model':<28}{'acc':>7}{'F1':>7}  verdict")
    for name, m in sorted(results.items(), key=lambda kv: -kv[1]["accuracy"]):
        d = m["accuracy"] - base
        if name == baseline:
            v = "BASELINE"
        elif d > 0.01:
            v = f"TRUST  (+{d*100:.1f} pts)"
        elif d < -0.01:
            v = f"DO NOT TRUST  ({d*100:.1f} pts)"
        else:
            v = "NO ADVANTAGE"
        print(f"{name:<28}{m['accuracy']:>7.3f}{m['macro_f1']:>7.3f}  {v}")
    print("=" * 60)


def main():
    print("Loading real cells (pbmc68k_reduced)...")
    adata = sc.datasets.pbmc68k_reduced()
    labels = adata.obs["bulk_labels"].astype(str).values
    classes = sorted(set(labels))
    y = np.array([classes.index(l) for l in labels])
    print(f"  {adata.n_obs} cells x {adata.n_vars} genes, {len(classes)} cell types")

    results = {}

    # --- baselines on the processed matrix (same as before) ---
    Xp = np.asarray(adata.X.todense() if hasattr(adata.X, "todense") else adata.X,
                    dtype=np.float32)
    results["PCA baseline (classical)"] = annotation_task(PCABaseline().embed(Xp), y)
    results["Raw genes (no model)"] = annotation_task(RawGenes().embed(Xp), y)

    # --- every scGPT model found in models/ ---
    # scGPT wants count-like input; reconstruct it from the lognorm 'raw' layer.
    raw = adata.raw.to_adata() if adata.raw is not None else adata.copy()
    rawX = raw.X.toarray() if hasattr(raw.X, "toarray") else np.asarray(raw.X)
    counts = np.expm1(rawX).astype(np.float32)          # approx normalized counts

    models = find_models()
    if not models:
        print("\nNo scGPT models found in models/. Add a checkpoint folder.")
    for label, model_dir in models:
        print(f"\nRunning {label} (CPU, be patient)...")
        sc_adata = ad.AnnData(X=counts.copy(), obs=adata.obs.copy(), var=raw.var.copy())
        sc_adata.var["gene_name"] = sc_adata.var.index.astype(str)
        X_scgpt = scgpt_embedding(sc_adata, model_dir)
        print(f"  {label} embedding shape: {X_scgpt.shape}")
        results[label] = annotation_task(X_scgpt, y)

    rmse_free_report(results)


if __name__ == "__main__":
    main()
