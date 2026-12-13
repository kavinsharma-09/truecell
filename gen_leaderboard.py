"""Produce leaderboard results JSON by running the TrueCell eval across several
synthetic 'datasets' (standing in for tissues) and several models.

    python gen_leaderboard.py  ->  writes leaderboard.json

Replace load_synthetic with CELLxGENE subsets and the stubs with real models
to turn this into the live public benchmark.
"""
import json
from truecell.data import load_synthetic
from truecell.models import PCABaseline, FoundationModelStub
from truecell.tasks import annotation_task
from truecell.report import build_trust_report

# Datasets stand in for real tissues/benchmarks. Difficulty varies to mimic
# how model performance differs across data (easy blood vs messy tumor, etc.).
DATASETS = [
    {"name": "PBMC (easy)",       "kw": dict(n_genes=300, n_types=8,  separation=2.0, noise=2.5)},
    {"name": "Lung atlas (med)",  "kw": dict(n_genes=180, n_types=10, separation=1.4, noise=3.5)},
    {"name": "Tumor TME (hard)",  "kw": dict(n_genes=120, n_types=12, separation=1.0, noise=4.0)},
]

def make_models():
    m = []
    b = PCABaseline(n_components=50); b.name = "PCA baseline (classical)"
    s1 = FoundationModelStub(dim=64, quality=0.0, seed=1); s1.name = "scGPT (stub)"
    s2 = FoundationModelStub(dim=64, quality=0.6, seed=2); s2.name = "Geneformer (stub)"
    s3 = FoundationModelStub(dim=64, quality=0.95, seed=3); s3.name = "scFoundation (stub)"
    return [b, s1, s2, s3]

def main():
    out = {"task": "cell-type annotation (held-out accuracy)",
           "baseline": "PCA baseline (classical)",
           "note": "Synthetic demo data + stub models. Swap for CELLxGENE + real "
                   "model weights to make this the live public benchmark.",
           "datasets": []}

    for ds in DATASETS:
        data = load_synthetic(n_cells=3000, seed=0, **ds["kw"])
        results = {}
        for model in make_models():
            emb = model.embed(data.X)
            metrics = annotation_task(emb, data.y, seed=0)
            results[model.name] = metrics
        report = build_trust_report(results, baseline_name="PCA baseline (classical)")
        rows = [{"model": "PCA baseline (classical)",
                 "accuracy": round(report["baseline_accuracy"], 3),
                 "delta": 0.0, "verdict": "BASELINE"}]
        for name, v in report["models"].items():
            rows.append({"model": name, "accuracy": round(v["accuracy"], 3),
                         "delta": v["delta_vs_baseline"], "verdict": v["verdict"]})
        rows.sort(key=lambda r: r["accuracy"], reverse=True)
        out["datasets"].append({"name": ds["name"], "rows": rows})

    with open("leaderboard.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
