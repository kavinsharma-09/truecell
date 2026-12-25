"""Data-size sweep: does the foundation-model advantage depend on dataset size?

For each dataset, embed every cell ONCE with scGPT (the slow part), then evaluate
cell-type annotation at several training-set sizes. The classical PCA baseline is
refit at each size, so the comparison is fair. Reveals the crossover: foundation
models tend to help when data is scarce and lose the edge when it's plentiful.

    conda activate scgpt
    python -m truecell.run_sizesweep

Writes sizesweep_results.csv and prints a crossover table.

SPEED: scGPT embeds CAP cells per dataset per model once. For a quick test keep
CAP small (e.g. 800). For the real result set CAP = 2500 and run overnight / on a GPU.
"""
import os, glob, csv, warnings, traceback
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

CAP = 2500                           # cells embedded per dataset (overnight run)
SIZES = [150, 300, 600, 1200, None]  # training sizes; None = all CAP cells
SEED = 0                             # seed for which cells get embedded
SEEDS = [0, 1, 2]                    # eval seeds (subsample + split) for error bars


def find_models():
    out = []
    if os.path.isdir(MODELS_ROOT):
        for name in sorted(os.listdir(MODELS_ROOT)):
            d = os.path.join(MODELS_ROOT, name)
            if os.path.isfile(os.path.join(d, "best_model.pt")):
                out.append(("scGPT (" + name.replace("scGPT_", "").replace("scGPT-", "") + ")", d))
    return out


def dataset_list():
    ds = [("pbmc68k_reduced", lambda: sc.datasets.pbmc68k_reduced(), "bulk_labels"),
          ("pbmc3k_processed", lambda: sc.datasets.pbmc3k_processed(), "louvain")]
    for f in sorted(glob.glob(os.path.join(DATA_DIR, "*.h5ad"))):
        ds.append((os.path.splitext(os.path.basename(f))[0], (lambda p=f: sc.read_h5ad(p)), "cell_type"))
    return ds


def counts_and_genes(adata):
    if adata.raw is not None:
        raw = adata.raw.to_adata()
        X = raw.X.toarray() if hasattr(raw.X, "toarray") else np.asarray(raw.X)
        X = np.expm1(X); var = raw.var.copy()
    else:
        X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
        var = adata.var.copy()
    return np.clip(np.nan_to_num(X), 0, None).astype(np.float32), var


def scgpt_embedding(counts, var, model_dir, obs):
    a = ad.AnnData(X=counts.copy(), obs=obs.copy(), var=var.copy())
    a.var["gene_name"] = a.var.index.astype(str)
    out = embed_data(a, model_dir, gene_col="gene_name", device="cpu",
                     use_fast_transformer=False, return_new_adata=True, batch_size=32)
    return np.asarray(out.obsm["X_scGPT"]) if "X_scGPT" in getattr(out, "obsm", {}) else np.asarray(out.X)


def strat_idx(labels, n, seed):
    """Indices for a stratified subsample of ~n cells, >=2 per kept class."""
    df = pd.DataFrame({"l": labels}, index=np.arange(len(labels)))
    if n is None or n >= len(labels):
        idx = df.index.to_numpy()
    else:
        frac = n / len(labels)
        take = df.groupby("l", group_keys=False).apply(
            lambda g: g.sample(n=max(2, round(len(g) * frac)), random_state=seed))
        idx = take.index.to_numpy()
    y = labels[idx]
    vc = pd.Series(y).value_counts(); good = set(vc[vc >= 2].index)
    return np.sort(idx[np.array([l in good for l in y])])


def prep(adata, label_col):
    lab = adata.obs[label_col].astype(str)
    keep = lab.value_counts()[lambda s: s >= 50].index          # major types only
    adata = adata[lab.isin(keep)].copy()
    lab = adata.obs[label_col].astype(str)
    if adata.n_obs > CAP:
        idx = strat_idx(lab.values, CAP, SEED)
        adata = adata[idx].copy()
    return adata


def main():
    models = find_models()
    print(f"scGPT checkpoints: {[m[0] for m in models]}  |  CAP={CAP}  SIZES={SIZES}\n")
    rows = []
    for name, loader, label_col in dataset_list():
        try:
            print(f"=== {name} ===")
            adata = prep(loader(), label_col)
            labels = adata.obs[label_col].astype(str).values
            classes = sorted(set(labels)); y = np.array([classes.index(l) for l in labels])
            Xmain = preprocess(np.asarray(adata.X.todense() if hasattr(adata.X, "todense") else adata.X,
                                          dtype=np.float32))
            counts, var = counts_and_genes(adata)
            # embed every cell ONCE per model (the slow step)
            embs = {}
            for mlabel, mdir in models:
                print(f"  embedding all {adata.n_obs} cells with {mlabel} ...")
                embs[mlabel] = scgpt_embedding(counts, var, mdir, adata.obs)

            for size in SIZES:
                tgt = "full" if size is None else str(size)
                deltas = {m: [] for m in embs}
                for seed in SEEDS:
                    idx = strat_idx(labels, size, seed)
                    ys = y[idx]; nshow = len(idx)
                    base = annotation_task(PCABaseline().embed(Xmain[idx]), ys, seed=seed)["accuracy"]
                    rows.append([name, tgt, nshow, seed, "PCA baseline", round(base, 4), 0.0])
                    rawm = annotation_task(RawGenes().embed(Xmain[idx]), ys, seed=seed)["accuracy"]
                    rows.append([name, tgt, nshow, seed, "Raw genes", round(rawm, 4), round(rawm - base, 4)])
                    for mlabel in embs:
                        acc = annotation_task(embs[mlabel][idx], ys, seed=seed)["accuracy"]
                        rows.append([name, tgt, nshow, seed, mlabel, round(acc, 4), round(acc - base, 4)])
                        deltas[mlabel].append(acc - base)
                line = f"  target={tgt:>4}"
                for mlabel in embs:
                    arr = np.array(deltas[mlabel])
                    line += f"  {mlabel} Δ={arr.mean():+.3f}±{arr.std():.3f}"
                print(line)
        except Exception as e:
            print(f"  FAILED on {name}: {type(e).__name__}: {e}")
            traceback.print_exc()

    # save + crossover summary
    with open(os.path.join(HERE, "sizesweep_results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "size_target", "n_cells", "seed", "model", "accuracy", "delta_vs_baseline"])
        w.writerows(rows)

    df = pd.DataFrame(rows, columns=["dataset", "size_target", "n", "seed", "model", "acc", "delta"])
    fm = df[df["model"].str.startswith("scGPT")]
    order = [s for s in ([str(x) for x in SIZES if x is not None] + ["full"])
             if s in set(fm["size_target"])]
    print("\n" + "=" * 70)
    print(f"CROSSOVER: scGPT delta vs baseline (mean ± std over {len(SEEDS)} seeds x datasets)")
    print("=" * 70)
    for model in sorted(fm["model"].unique()):
        sub = fm[fm["model"] == model]
        print(f"\n{model}:")
        for tgt in order:
            s = sub[sub["size_target"] == tgt]["delta"]
            if len(s) == 0:
                continue
            print(f"  target {tgt:>4} cells:  mean delta {s.mean():+.3f} ± {s.std():.3f}")
    print("\nSaved sizesweep_results.csv")


if __name__ == "__main__":
    main()
