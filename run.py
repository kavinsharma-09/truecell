"""End-to-end MVP run: data -> embeddings -> annotation task -> trust report.

    python -m truecell.run
"""
from truecell.data import load_synthetic
from truecell.models import PCABaseline, FoundationModelStub
from truecell.tasks import annotation_task
from truecell.report import build_trust_report, render


def main():
    data = load_synthetic(n_cells=3000, n_genes=120, n_types=10, seed=0,
                          separation=1.0, noise=4.0, batch_strength=1.5)

    # The roster. In the real benchmark, swap the stubs for ScGPTModel(),
    # GeneformerModel(), etc. Here we show a weak model and a strong one so the
    # trust report demonstrates both verdicts.
    weak = FoundationModelStub(dim=64, quality=0.0); weak.name = "hype_model(weak)"
    strong = FoundationModelStub(dim=64, quality=0.95); strong.name = "good_model(strong)"
    models = [PCABaseline(n_components=50), weak, strong]

    results = {}
    for model in models:
        emb = model.embed(data.X)
        metrics = annotation_task(emb, data.y, seed=0)
        results[model.name] = metrics
        print(f"{model.name:>20}:  acc={metrics['accuracy']:.3f}  "
              f"f1={metrics['macro_f1']:.3f}")

    report = build_trust_report(results, baseline_name="PCA_baseline")
    print()
    print(render(report))


if __name__ == "__main__":
    main()
