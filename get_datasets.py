"""Phase 1 data: pull several labeled HUMAN datasets from CELLxGENE Census.

CELLxGENE Census uses one standardized cell-type ontology across all datasets,
so the labels are comparable across tissues. We pull a capped sample per tissue
and save each as data/<tissue>.h5ad (raw counts in X, cell_type in obs, gene
symbols as var_names, Ensembl IDs in var['ensembl_id']).

Run in a fresh, modern environment (keeps it away from the pinned scgpt/geneformer envs):

    conda create -n tcdata python=3.11 -y
    conda activate tcdata
    pip install cellxgene-census scanpy
    python get_datasets.py              # saves into ./data/

Then the scGPT / Geneformer benchmark scripts just load these .h5ad files.
"""
import os
import numpy as np
import scanpy as sc
import cellxgene_census

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)

CENSUS_VERSION = "stable"          # pin to a dated version later for reproducibility
N_PER = 3000                        # cells sampled per tissue
MIN_CELLS_PER_TYPE = 50             # drop rare cell types
MIN_TYPES = 3                       # need at least this many types to be useful
SEED = 0

# smallest tissues first, so you see results quickly; blood (huge) is last
TISSUES = ["pancreas", "heart", "liver", "kidney", "lung", "blood"]


def fetch_tissue(census, human, tissue, rng):
    flt = (f"tissue_general == '{tissue}' and is_primary_data == True "
           f"and disease == 'normal' and suspension_type == 'cell'")
    # 1) read just the labels + ids (cheap), then subsample
    print(f"  reading {tissue} metadata (this is the slow step for big tissues)...")
    obs = human.obs.read(value_filter=flt,
                         column_names=["soma_joinid", "cell_type"]).concat().to_pandas()
    print(f"  {len(obs):,} candidate cells; subsampling to {N_PER}...")
    obs = obs[~obs["cell_type"].astype(str).str.lower().isin(["unknown", "", "na", "nan"])]
    vc = obs["cell_type"].value_counts()
    keep = vc[vc >= MIN_CELLS_PER_TYPE].index
    obs = obs[obs["cell_type"].isin(keep)]
    if obs["cell_type"].nunique() < MIN_TYPES:
        print(f"  {tissue}: only {obs['cell_type'].nunique()} usable types, skipping")
        return None
    if len(obs) > N_PER:
        obs = obs.sample(n=N_PER, random_state=SEED)
    ids = obs["soma_joinid"].to_numpy().tolist()

    # 2) fetch the actual expression for just those cells (raw counts)
    print(f"  fetching expression for {len(ids)} cells...")
    adata = cellxgene_census.get_anndata(
        census, organism="Homo sapiens", obs_coords=ids,
        obs_column_names=["cell_type", "tissue_general", "assay"],
        var_column_names=["feature_id", "feature_name"])
    adata.var["ensembl_id"] = adata.var["feature_id"].astype(str)
    adata.var["gene_symbol"] = adata.var["feature_name"].astype(str)
    adata.var_names = adata.var["gene_symbol"]                 # gene symbols as index
    adata.var_names_make_unique()
    adata.var.index.name = None                               # avoid name/column clash
    for c in ("feature_id", "feature_name"):                  # drop the originals
        if c in adata.var.columns:
            del adata.var[c]
    adata.obs["cell_type"] = adata.obs["cell_type"].astype(str)
    return adata


def main():
    rng = np.random.default_rng(SEED)
    print(f"Opening CELLxGENE Census ({CENSUS_VERSION})...")
    with cellxgene_census.open_soma(census_version=CENSUS_VERSION) as census:
        human = census["census_data"]["homo_sapiens"]
        for tissue in TISSUES:
            try:
                print(f"\nFetching {tissue} ...")
                adata = fetch_tissue(census, human, tissue, rng)
                if adata is None:
                    continue
                path = os.path.join(OUT, f"{tissue}.h5ad")
                adata.write_h5ad(path)
                print(f"  saved {adata.n_obs} cells x {adata.n_vars} genes, "
                      f"{adata.obs['cell_type'].nunique()} cell types -> {path}")
            except Exception as e:
                print(f"  {tissue}: FAILED {type(e).__name__}: {e}")
    print("\nDone. Datasets in ./data/")


if __name__ == "__main__":
    main()
