"""Benchmark the REAL Geneformer foundation model on real cells, vs the baseline.

Run from your Desktop, inside the geneformer conda env:

    conda activate geneformer
    python -m truecell.run_geneformer

Place this file inside the `truecell` folder (next to tasks.py, engine.py).
Assumes the Geneformer repo is cloned at ~/Desktop/Geneformer.

NOTE: this is the trickiest script, Geneformer's tokenize+embed pipeline is
fiddly and version-sensitive. If it errors, paste the whole error and we fix the
exact line.
"""
import os, warnings, tempfile, pickle
import numpy as np
import scanpy as sc
import anndata as ad

warnings.filterwarnings("ignore")
if not hasattr(os, "sched_getaffinity"):
    os.sched_getaffinity = lambda pid=0: set(range(os.cpu_count() or 1))

# ---- Make Geneformer's hardcoded "cuda" run on this Mac's CPU instead. ----
import torch
_DEV = "cpu"
def _fix(d):
    try:
        return _DEV if (d is not None and "cuda" in str(d)) else d
    except Exception:
        return d
for _fn in ["tensor", "as_tensor", "zeros", "ones", "empty", "arange", "full", "randn"]:
    _orig = getattr(torch, _fn)
    def _mk(_orig):
        def _w(*a, **k):
            if "device" in k:
                k["device"] = _fix(k["device"])
            return _orig(*a, **k)
        return _w
    setattr(torch, _fn, _mk(_orig))
_tto = torch.Tensor.to
torch.Tensor.to = lambda self, *a, **k: _tto(self, *[_fix(x) if isinstance(x, (str, torch.device)) else x for x in a], **({**k, "device": _fix(k["device"])} if "device" in k else k))
_mto = torch.nn.Module.to
torch.nn.Module.to = lambda self, *a, **k: _mto(self, *[_fix(x) if isinstance(x, (str, torch.device)) else x for x in a], **({**k, "device": _fix(k["device"])} if "device" in k else k))
torch.Tensor.cuda = lambda self, *a, **k: self.to(_DEV)
torch.nn.Module.cuda = lambda self, *a, **k: self.to(_DEV)
torch.cuda.is_available = lambda: False
# -------------------------------------------------------------------------

from truecell.tasks import annotation_task
from truecell.engine import PCABaseline, RawGenes
from geneformer import TranscriptomeTokenizer, EmbExtractor

GF_REPO = os.path.expanduser("~/Desktop/Geneformer")
MODEL_DIR = os.path.join(GF_REPO, "Geneformer-V2-104M")
NAME_ID_PKL = os.path.join(GF_REPO, "geneformer", "gene_name_id_dict_gc104M.pkl")


def main():
    print("Loading real cells (pbmc68k_reduced)...")
    adata = sc.datasets.pbmc68k_reduced()
    labels = adata.obs["bulk_labels"].astype(str).values
    classes = sorted(set(labels))
    y = np.array([classes.index(l) for l in labels])
    print(f"  {adata.n_obs} cells x {adata.n_vars} genes, {len(classes)} cell types")

    results = {}
    Xp = np.asarray(adata.X.todense() if hasattr(adata.X, "todense") else adata.X,
                    dtype=np.float32)
    results["PCA baseline (classical)"] = annotation_task(PCABaseline().embed(Xp), y)
    results["Raw genes (no model)"] = annotation_task(RawGenes().embed(Xp), y)

    # --- build Geneformer input: count-like X, ensembl_id in var, n_counts in obs ---
    raw = adata.raw.to_adata() if adata.raw is not None else adata.copy()
    rawX = raw.X.toarray() if hasattr(raw.X, "toarray") else np.asarray(raw.X)
    counts = np.rint(np.expm1(rawX)).astype(np.float32)        # approx integer counts
    gf = ad.AnnData(X=counts, obs=adata.obs.copy(), var=raw.var.copy())

    with open(NAME_ID_PKL, "rb") as f:
        name2id = pickle.load(f)
    gf.var["ensembl_id"] = [name2id.get(str(g), None) for g in gf.var_names]
    n_mapped = int(gf.var["ensembl_id"].notna().sum())
    print(f"  mapped {n_mapped}/{gf.n_vars} gene names to Ensembl IDs")
    gf = gf[:, gf.var["ensembl_id"].notna()].copy()
    gf.obs["n_counts"] = np.asarray(gf.X.sum(axis=1)).ravel()
    gf.obs["cell_order"] = np.arange(gf.n_obs)

    tmp = tempfile.mkdtemp()
    in_dir, out_dir = os.path.join(tmp, "in"), os.path.join(tmp, "out")
    os.makedirs(in_dir); os.makedirs(out_dir)
    gf.write_h5ad(os.path.join(in_dir, "data.h5ad"))

    # --- tokenize ---
    print("Tokenizing for Geneformer...")
    tk = TranscriptomeTokenizer(
        {"bulk_labels": "bulk_labels", "cell_order": "cell_order"}, nproc=1
    )
    tk.tokenize_data(in_dir, out_dir, "pbmc", file_format="h5ad")
    tokenized = os.path.join(out_dir, "pbmc.dataset")

    # --- extract cell embeddings ---
    print("Extracting Geneformer embeddings (CPU, slow, be patient)...")
    ee = EmbExtractor(
        model_type="Pretrained", num_classes=0, emb_mode="cell",
        emb_layer=-1, forward_batch_size=16, nproc=1,
        emb_label=["bulk_labels", "cell_order"],
    )
    embs_df = ee.extract_embs(MODEL_DIR, tokenized, out_dir, "pbmc_embs")

    # embedding columns = everything except the carried-over label columns
    label_names = {"bulk_labels", "cell_order"}
    emb_cols = [c for c in embs_df.columns if c not in label_names]
    X_gf = embs_df[emb_cols].to_numpy(dtype=np.float32)
    if "bulk_labels" in embs_df.columns:
        y_gf = np.array([classes.index(str(l)) for l in embs_df["bulk_labels"].values])
    else:
        y_gf = y  # embedding preserves cell order, so original labels align
    print(f"  Geneformer embedding shape: {X_gf.shape}")
    results["Geneformer (V2-104M)"] = annotation_task(X_gf, y_gf)

    # --- report ---
    base = results["PCA baseline (classical)"]["accuracy"]
    print("\n" + "=" * 62)
    print("TRUECELL TRUST REPORT  —  real Geneformer vs baseline")
    print("=" * 62)
    print(f"{'Model':<30}{'acc':>7}{'F1':>7}  verdict")
    for name, m in sorted(results.items(), key=lambda kv: -kv[1]["accuracy"]):
        d = m["accuracy"] - base
        if name == "PCA baseline (classical)":
            v = "BASELINE"
        elif d > 0.01:
            v = f"TRUST  (+{d*100:.1f} pts)"
        elif d < -0.01:
            v = f"DO NOT TRUST  ({d*100:.1f} pts)"
        else:
            v = "NO ADVANTAGE"
        print(f"{name:<30}{m['accuracy']:>7.3f}{m['macro_f1']:>7.3f}  {v}")
    print("=" * 62)


if __name__ == "__main__":
    main()
