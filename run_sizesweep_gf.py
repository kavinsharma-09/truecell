"""Data-size sweep with GENEFORMER (confirms the crossover isn't scGPT-specific).

    conda activate geneformer
    python -m truecell.run_sizesweep_gf

Embeds every cell once per dataset with Geneformer, then evaluates cell-type
annotation at several training sizes vs a refit PCA baseline. Writes
sizesweep_geneformer.csv and prints a crossover table (same format as the scGPT run).
Assumes the Geneformer repo is cloned at ~/Desktop/Geneformer.
"""
import os, glob, csv, warnings, tempfile, pickle, traceback
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
from scipy import sparse as sp

warnings.filterwarnings("ignore")
if not hasattr(os, "sched_getaffinity"):
    os.sched_getaffinity = lambda pid=0: set(range(os.cpu_count() or 1))

# make Geneformer's hardcoded cuda run on CPU
import torch
_DEV = "cpu"
def _fix(d):
    try: return _DEV if (d is not None and "cuda" in str(d)) else d
    except Exception: return d
for _fn in ["tensor", "as_tensor", "zeros", "ones", "empty", "arange", "full", "randn"]:
    _o = getattr(torch, _fn)
    setattr(torch, _fn, (lambda _o: (lambda *a, **k: _o(*a, **({**k, "device": _fix(k["device"])} if "device" in k else k))))(_o))
_tto = torch.Tensor.to
torch.Tensor.to = lambda self, *a, **k: _tto(self, *[_fix(x) if isinstance(x, (str, torch.device)) else x for x in a], **({**k, "device": _fix(k["device"])} if "device" in k else k))
_mto = torch.nn.Module.to
torch.nn.Module.to = lambda self, *a, **k: _mto(self, *[_fix(x) if isinstance(x, (str, torch.device)) else x for x in a], **({**k, "device": _fix(k["device"])} if "device" in k else k))
torch.Tensor.cuda = lambda self, *a, **k: self.to(_DEV)
torch.nn.Module.cuda = lambda self, *a, **k: self.to(_DEV)
torch.cuda.is_available = lambda: False

from truecell.tasks import annotation_task
from truecell.engine import PCABaseline, RawGenes, preprocess
from geneformer import TranscriptomeTokenizer, EmbExtractor

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
GF_REPO = os.path.expanduser("~/Desktop/Geneformer")
MODEL_DIR = os.path.join(GF_REPO, "Geneformer-V2-104M")
NAME_ID_PKL = os.path.join(GF_REPO, "geneformer", "gene_name_id_dict_gc104M.pkl")

CAP = 2500
SIZES = [150, 300, 600, 1200, None]
SEED = 0
SEEDS = [0, 1, 2]                    # eval seeds for error bars
MODEL_NAME = "Geneformer (V2-104M)"

with open(NAME_ID_PKL, "rb") as f:
    NAME2ID = pickle.load(f)


def dataset_list():
    ds = [("pbmc68k_reduced", lambda: sc.datasets.pbmc68k_reduced(), "bulk_labels"),
          ("pbmc3k_processed", lambda: sc.datasets.pbmc3k_processed(), "louvain")]
    for f in sorted(glob.glob(os.path.join(DATA_DIR, "*.h5ad"))):
        ds.append((os.path.splitext(os.path.basename(f))[0], (lambda p=f: sc.read_h5ad(p)), "cell_type"))
    return ds


def strat_idx(labels, n, seed):
    df = pd.DataFrame({"l": labels}, index=np.arange(len(labels)))
    if n is None or n >= len(labels):
        idx = df.index.to_numpy()
    else:
        frac = n / len(labels)
        take = df.groupby("l", group_keys=False).apply(
            lambda g: g.sample(n=max(2, round(len(g) * frac)), random_state=seed))
        idx = take.index.to_numpy()
    y = labels[idx]; vc = pd.Series(y).value_counts(); good = set(vc[vc >= 2].index)
    return np.sort(idx[np.array([l in good for l in y])])


def prep(adata, label_col):
    lab = adata.obs[label_col].astype(str)
    keep = lab.value_counts()[lambda s: s >= 50].index
    adata = adata[lab.isin(keep)].copy()
    if adata.n_obs > CAP:
        adata = adata[strat_idx(adata.obs[label_col].astype(str).values, CAP, SEED)].copy()
    return adata


def gf_counts_ens(adata):
    if adata.raw is not None:
        raw = adata.raw.to_adata()
        X = raw.X.toarray() if hasattr(raw.X, "toarray") else np.asarray(raw.X)
        X = np.expm1(X); var = raw.var.copy()
    else:
        X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
        var = adata.var.copy()
    X = np.clip(np.nan_to_num(X), 0, None).astype(np.float32)
    if "ensembl_id" in var.columns:
        ens = var["ensembl_id"].astype(str).values
    else:
        ens = np.array([NAME2ID.get(str(g), None) for g in var.index])
    return X, ens


def gf_embed_all(adata, label_col):
    """Embed all cells with Geneformer; return (X_gf, labels) aligned, dropping
    any cells Geneformer couldn't tokenize."""
    X, ens = gf_counts_ens(adata)
    keep = np.array([e is not None and str(e).startswith("ENSG") for e in ens])
    gf = ad.AnnData(X=sp.csr_matrix(X[:, keep]),      # Geneformer needs sparse X
                    var=pd.DataFrame(index=np.arange(keep.sum())))
    gf.var["ensembl_id"] = ens[keep].astype(str)
    gf.obs["label"] = adata.obs[label_col].astype(str).values
    gf.obs["cell_idx"] = np.arange(gf.n_obs)
    gf.obs["n_counts"] = np.asarray(gf.X.sum(1)).ravel()

    tmp = tempfile.mkdtemp(); ind, outd = os.path.join(tmp, "in"), os.path.join(tmp, "out")
    os.makedirs(ind); os.makedirs(outd)
    gf.write_h5ad(os.path.join(ind, "d.h5ad"))
    TranscriptomeTokenizer({"label": "label", "cell_idx": "cell_idx"}, nproc=1
                           ).tokenize_data(ind, outd, "d", file_format="h5ad")
    ee = EmbExtractor(model_type="Pretrained", num_classes=0, emb_mode="cell",
                      emb_layer=-1, forward_batch_size=16, nproc=1,
                      emb_label=["label", "cell_idx"])
    df = ee.extract_embs(MODEL_DIR, os.path.join(outd, "d.dataset"), outd, "emb")
    emb_cols = [c for c in df.columns if str(c).isdigit() or isinstance(c, (int, np.integer))]
    Xg = df[emb_cols].to_numpy(dtype=np.float32)
    lbl = df["label"].astype(str).values
    cidx = df["cell_idx"].to_numpy(dtype=int)      # original row position per embedding
    return Xg, lbl, cidx


def main():
    print(f"Geneformer size-sweep  |  CAP={CAP}  SIZES={SIZES}\n")
    rows = []
    for name, loader, label_col in dataset_list():
        try:
            print(f"=== {name} ===  embedding all cells with Geneformer ...")
            adata = prep(loader(), label_col)
            Xg, labels, cidx = gf_embed_all(adata, label_col)
            if Xg.shape[0] != adata.n_obs:
                print(f"  note: Geneformer kept {Xg.shape[0]}/{adata.n_obs} cells")
            # baseline features, realigned to the exact cells (and order) Geneformer returned
            Xmain_all = preprocess(np.asarray(adata.X.todense() if hasattr(adata.X, "todense") else adata.X,
                                              dtype=np.float32))
            Xmain = Xmain_all[cidx]        # row-aligned to Xg via cell_idx
            classes = sorted(set(labels)); y = np.array([classes.index(l) for l in labels])

            for size in SIZES:
                tgt = "full" if size is None else str(size)
                ds = []
                for seed in SEEDS:
                    idx = strat_idx(labels, size, seed)
                    ys = y[idx]; nshow = len(idx)
                    base = annotation_task(PCABaseline().embed(Xmain[idx]), ys, seed=seed)["accuracy"]
                    gfa = annotation_task(Xg[idx], ys, seed=seed)["accuracy"]
                    rows.append([name, tgt, nshow, seed, "PCA baseline", round(base, 4), 0.0])
                    rows.append([name, tgt, nshow, seed, MODEL_NAME, round(gfa, 4), round(gfa - base, 4)])
                    ds.append(gfa - base)
                a = np.array(ds)
                print(f"  target={tgt:>4}  geneformer Δ={a.mean():+.3f}±{a.std():.3f}")
        except Exception as e:
            print(f"  FAILED on {name}: {type(e).__name__}: {e}")
            traceback.print_exc()

    with open(os.path.join(HERE, "sizesweep_geneformer.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "size_target", "n_cells", "seed", "model", "accuracy", "delta_vs_baseline"])
        w.writerows(rows)

    df = pd.DataFrame(rows, columns=["dataset", "size_target", "n", "seed", "model", "acc", "delta"])
    fm = df[df["model"] == MODEL_NAME]
    order = [s for s in (["150", "300", "600", "1200", "full"]) if s in set(fm["size_target"])]
    print("\n" + "=" * 66 + f"\nCROSSOVER: {MODEL_NAME} delta vs baseline (mean ± std over {len(SEEDS)} seeds x datasets)\n" + "=" * 66)
    for tgt in order:
        s = fm[fm["size_target"] == tgt]["delta"]
        print(f"  target {tgt:>4} cells:  mean delta {s.mean():+.3f} ± {s.std():.3f}")
    print("\nSaved sizesweep_geneformer.csv")


if __name__ == "__main__":
    main()
