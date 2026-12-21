"""Benchmark scGPT across ALL datasets (data/*.h5ad + built-in pbmc), vs baseline.

    conda activate scgpt
    python -m truecell.run_scgpt

Place inside the `truecell` folder. scGPT checkpoints auto-detected in models/.
Downloaded datasets live in data/ (raw counts, cell_type, gene symbols, ensembl_id).

SPEED: scGPT on CPU is slow (~minutes per 1000 cells per model). For a quick
sanity check first, set MAX_CELLS = 600 below; once it works, set MAX_CELLS = None
and run the full thing (likely overnight on CPU, or move to a GPU).
"""
import os, glob, warnings, traceback
import numpy as np
import pandas as pd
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
DATA_DIR = os.path.join(HERE, "data")

MAX_CELLS = 600        # set to None for the full run; small number = fast test
SEED = 0


def find_models():
    found = []
    if os.path.isdir(MODELS_ROOT):
        for name in sorted(os.listdir(MODELS_ROOT)):
            d = os.path.join(MODELS_ROOT, name)
            if os.path.isfile(os.path.join(d, "best_model.pt")):
                label = "scGPT (" + name.replace("scGPT_", "").replace("scGPT-", "") + ")"
                found.append((label, d))
    return found


def dataset_list():
    ds = [("pbmc68k_reduced", lambda: sc.datasets.pbmc68k_reduced(), "bulk_labels"),
          ("pbmc3k_processed", lambda: sc.datasets.pbmc3k_processed(), "louvain")]
    for f in sorted(glob.glob(os.path.join(DATA_DIR, "*.h5ad"))):
        name = os.path.splitext(os.path.basename(f))[0]
        ds.append((name, (lambda p=f: sc.read_h5ad(p)), "cell_type"))
    return ds


def counts_and_genes(adata):
    """Non-negative count-like matrix + var with gene names, for scGPT."""
    if adata.raw is not None:                       # pbmc: raw layer is lognorm
        raw = adata.raw.to_adata()
        X = raw.X.toarray() if hasattr(raw.X, "toarray") else np.asarray(raw.X)
        X = np.expm1(X); var = raw.var.copy()
    else:                                           # census files: X is raw counts
        X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
        var = adata.var.copy()
    X = np.clip(np.nan_to_num(X), 0, None).astype(np.float32)
    return X, var


def scgpt_embedding(counts, var, model_dir, obs):
    a = ad.AnnData(X=counts.copy(), obs=obs.copy(), var=var.copy())
    a.var["gene_name"] = a.var.index.astype(str)
    out = embed_data(a, model_dir, gene_col="gene_name", device="cpu",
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
    print(f"scGPT checkpoints: {[m[0] for m in models] or 'NONE'}")
    print(f"MAX_CELLS = {MAX_CELLS} (set to None for the full run)\n")
    summary = []
    for name, loader, label_col in dataset_list():
        try:
            print(f"Loading {name} ...")
            adata = loader()
            if label_col not in adata.obs:
                print(f"  skip: no '{label_col}'"); continue
            # keep only well-represented cell types (CELLxGENE labels are very
            # fine-grained; drop the long tail of rare types)
            lab = adata.obs[label_col].astype(str)
            keep = lab.value_counts()[lambda s: s >= 50].index
            adata = adata[lab.isin(keep)].copy()
            # stratified subsample for speed: keep >=2 cells of every kept type
            if MAX_CELLS and adata.n_obs > MAX_CELLS:
                frac = MAX_CELLS / adata.n_obs
                tmp = pd.DataFrame({"l": adata.obs[label_col].astype(str).values},
                                   index=np.arange(adata.n_obs))
                take = tmp.groupby("l", group_keys=False).apply(
                    lambda g: g.sample(n=max(2, round(len(g) * frac)), random_state=SEED))
                adata = adata[np.sort(take.index.to_numpy())].copy()
            labels = adata.obs[label_col].astype(str).values
            # final guard: drop any class with <2 members so the split works
            vc2 = pd.Series(labels).value_counts()
            good = set(vc2[vc2 >= 2].index)
            mask = np.array([l in good for l in labels])
            adata = adata[mask].copy(); labels = labels[mask]
            classes = sorted(set(labels)); y = np.array([classes.index(l) for l in labels])
            print(f"  {adata.n_obs} cells, {len(classes)} types")

            Xmain = preprocess(np.asarray(adata.X.todense() if hasattr(adata.X, "todense") else adata.X,
                                          dtype=np.float32))
            results = {"PCA baseline": annotation_task(PCABaseline().embed(Xmain), y),
                       "Raw genes": annotation_task(RawGenes().embed(Xmain), y)}
            counts, var = counts_and_genes(adata)
            for mlabel, mdir in models:
                print(f"  embedding with {mlabel} ...")
                results[mlabel] = annotation_task(scgpt_embedding(counts, var, mdir, adata.obs), y)

            base = report(name, results)
            for n, m in results.items():
                if n not in ("PCA baseline", "Raw genes"):
                    summary.append((name, n, round(m["accuracy"] - base, 3)))
        except Exception as e:
            print(f"  FAILED on {name}: {type(e).__name__}: {e}")
            traceback.print_exc()

    print(f"\n{'='*60}\nSUMMARY: foundation model vs PCA baseline (accuracy delta)\n{'='*60}")
    for ds, model, d in summary:
        tag = "beats" if d > 0.01 else ("ties" if d >= -0.01 else "loses to")
        print(f"  {model:<22} {tag:>9} baseline on {ds}  ({d:+.3f})")
    wins = sum(1 for _, _, d in summary if d > 0.01)
    print(f"\n  foundation-model runs that beat the baseline: {wins}/{len(summary)}")


if __name__ == "__main__":
    main()
