"""Benchmark real scGPT checkpoints across MULTIPLE real datasets, vs baseline.

Tests whether "foundation models don't beat a classical baseline" holds across
several datasets, not just one. Runs in the scgpt conda env (which can download
the extra scanpy datasets).

    conda activate scgpt
    python -m truecell.run_scgpt

Place inside the `truecell` folder. scGPT checkpoints auto-detected in models/.
"""
import os, warnings, traceback
import numpy as np
import scanpy as sc
import anndata as ad

warnings.filterwarnings("ignore")
if not hasattr(os, "sched_getaffinity"):
    os.sched_getaffinity = lambda pid=0: set()

from truecell.tasks import annotation_task
from truecell.engine import PCABaseline, RawGenes, preprocess
from scgpt.tasks import embed_data

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_ROOT = os.path.join(HERE, "models")

# (display name, loader, label column in .obs)
# Human datasets only — scGPT's vocabulary is human gene symbols. (paul15 is
# MOUSE data, so only ~10/3451 genes match; it's the wrong tool for it.)
DATASETS = [
    ("pbmc68k_reduced", sc.datasets.pbmc68k_reduced, "bulk_labels"),
    ("pbmc3k_processed", sc.datasets.pbmc3k_processed, "louvain"),
]


def find_models():
    found = []
    if os.path.isdir(MODELS_ROOT):
        for name in sorted(os.listdir(MODELS_ROOT)):
            d = os.path.join(MODELS_ROOT, name)
            if os.path.isfile(os.path.join(d, "best_model.pt")):
                label = "scGPT (" + name.replace("scGPT_", "").replace("scGPT-", "") + ")"
                found.append((label, d))
    return found


def counts_and_genes(adata):
    """Return approx counts (non-negative) + a var frame with gene names."""
    if adata.raw is not None:
        raw = adata.raw.to_adata()
        X = raw.X.toarray() if hasattr(raw.X, "toarray") else np.asarray(raw.X)
        X = np.expm1(X)                       # undo log1p on the lognorm raw layer
        var = raw.var.copy()
    else:
        X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
        var = adata.var.copy()                # paul15: already raw counts
    X = np.clip(np.nan_to_num(X), 0, None).astype(np.float32)
    return X, var


def scgpt_embedding(counts, var, model_dir, obs):
    sc_adata = ad.AnnData(X=counts.copy(), obs=obs.copy(), var=var.copy())
    sc_adata.var["gene_name"] = sc_adata.var.index.astype(str)
    out = embed_data(sc_adata, model_dir, gene_col="gene_name", device="cpu",
                     use_fast_transformer=False, return_new_adata=True, batch_size=32)
    return np.asarray(out.obsm["X_scGPT"]) if "X_scGPT" in getattr(out, "obsm", {}) else np.asarray(out.X)


def report(name, results):
    base = results["PCA baseline"]["accuracy"]
    print(f"\n{'='*60}\n{name}\n{'='*60}")
    print(f"{'Model':<26}{'acc':>7}{'F1':>7}  verdict")
    for n, m in sorted(results.items(), key=lambda kv: -kv[1]["accuracy"]):
        d = m["accuracy"] - base
        v = ("BASELINE" if n == "PCA baseline"
             else f"TRUST (+{d*100:.1f})" if d > 0.01
             else f"DO NOT TRUST ({d*100:.1f})" if d < -0.01 else "NO ADVANTAGE")
        print(f"{n:<26}{m['accuracy']:>7.3f}{m['macro_f1']:>7.3f}  {v}")
    return base


def main():
    models = find_models()
    print(f"scGPT checkpoints found: {[m[0] for m in models] or 'NONE'}")
    summary = []
    for name, loader, label_col in DATASETS:
        try:
            print(f"\nLoading {name} ...")
            adata = loader()
            if label_col not in adata.obs:
                print(f"  skip: no '{label_col}' labels"); continue
            labels = adata.obs[label_col].astype(str).values
            classes = sorted(set(labels))
            y = np.array([classes.index(l) for l in labels])
            print(f"  {adata.n_obs} cells x {adata.n_vars} genes, {len(classes)} types")

            Xmain = np.asarray(adata.X.todense() if hasattr(adata.X, "todense") else adata.X,
                               dtype=np.float32)
            Xmain = preprocess(Xmain)
            results = {"PCA baseline": annotation_task(PCABaseline().embed(Xmain), y),
                       "Raw genes": annotation_task(RawGenes().embed(Xmain), y)}

            counts, var = counts_and_genes(adata)
            for mlabel, mdir in models:
                print(f"  embedding with {mlabel} (CPU)...")
                X = scgpt_embedding(counts, var, mdir, adata.obs)
                results[mlabel] = annotation_task(X, y)

            base = report(name, results)
            for n, m in results.items():
                if n not in ("PCA baseline", "Raw genes"):
                    summary.append((name, n, round(m["accuracy"] - base, 3)))
        except Exception as e:
            print(f"  FAILED on {name}: {e}")
            traceback.print_exc()

    print(f"\n{'='*60}\nSUMMARY: foundation model vs PCA baseline (accuracy delta)\n{'='*60}")
    for ds, model, d in summary:
        tag = "beats" if d > 0.01 else ("ties" if d >= -0.01 else "loses to")
        print(f"  {model:<22} {tag:>9} baseline on {ds}  ({d:+.3f})")
    wins = sum(1 for _, _, d in summary if d > 0.01)
    print(f"\n  foundation-model runs that beat the baseline: {wins}/{len(summary)}")


if __name__ == "__main__":
    main()
