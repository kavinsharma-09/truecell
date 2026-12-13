"""Embedding models.

Every model exposes the same interface: `.embed(X) -> (n_cells, dim)`.
TrueCell compares foundation models against classical baselines on equal terms.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class EmbeddingModel:
    name = "base"

    def embed(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class PCABaseline(EmbeddingModel):
    """The honest yardstick. A fancy model must beat this to be worth trusting."""
    name = "PCA_baseline"

    def __init__(self, n_components=50):
        self.n_components = n_components
        self._scaler = StandardScaler()
        self._pca = None

    def embed(self, X):
        Xs = self._scaler.fit_transform(X)
        n_comp = min(self.n_components, Xs.shape[1], Xs.shape[0])
        self._pca = PCA(n_components=n_comp, random_state=0)
        return self._pca.fit_transform(Xs)


class FoundationModelStub(EmbeddingModel):
    """Stand-in for a real foundation model (scGPT, Geneformer, ...).

    MVP: a deterministic random projection, so the pipeline runs with no weights.
    REAL: replace `embed` with loading the model and running inference to get
    the learned cell embeddings. Keep the same return shape and the leaderboard
    code does not change.
    """
    name = "foundation_stub"

    def __init__(self, dim=64, seed=1, quality=0.0):
        """`quality` in [0,1] blends in true signal so you can simulate a model
        that is better (->1) or no better (->0) than the baseline. Set to 0 for
        a pure-noise stub; remove entirely when you plug in a real model."""
        self.dim = dim
        self.seed = seed
        self.quality = quality

    def embed(self, X):
        rng = np.random.default_rng(self.seed)
        proj = rng.normal(0, 1, size=(X.shape[1], self.dim))
        noisy = X @ proj
        if self.quality <= 0:
            return noisy  # pure stub: no real learned structure
        # Simulate a genuinely useful model by blending in a denoised (PCA) view.
        n_comp = min(self.dim, X.shape[1], X.shape[0])
        clean = PCA(n_components=n_comp, random_state=self.seed).fit_transform(X)
        # pad clean to match noisy width if needed
        if clean.shape[1] < noisy.shape[1]:
            pad = np.zeros((clean.shape[0], noisy.shape[1] - clean.shape[1]))
            clean = np.hstack([clean, pad])
        return (1 - self.quality) * noisy + self.quality * clean


def default_models():
    """The roster evaluated in the MVP run.

    Swap FoundationModelStub for real model wrappers as you build them, e.g.
    [PCABaseline(), ScGPTModel(), GeneformerModel()].
    """
    return [PCABaseline(), FoundationModelStub()]
