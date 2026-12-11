"""Attenuate dominant reference variation before cosine patch matching."""
import faiss
import numpy as np

from src.part2.gpu_index import ExactGPUIndex
from src.part3.oas import OASInspector

DIRECTIONS = 64
STRENGTH = 0.5


def fit_directions(bank):
    vectors = np.asarray(bank, dtype=np.float64)
    if vectors.ndim != 2 or not np.isfinite(vectors).all() or min(vectors.shape) <= DIRECTIONS:
        raise ValueError("Reference bank is too small or contains invalid descriptors")
    mean = vectors.mean(axis=0)
    centered = vectors - mean
    _, basis = np.linalg.eigh(centered.T @ centered / len(vectors))
    return mean.astype(np.float32), np.ascontiguousarray(basis[:, -DIRECTIONS:], dtype=np.float32)


def attenuate(vectors, mean, directions):
    vectors = np.asarray(vectors, dtype=np.float32)
    projection = ((vectors - mean) @ directions) @ directions.T
    result = np.ascontiguousarray(vectors - STRENGTH * projection)
    if not np.isfinite(result).all() or np.any(np.linalg.norm(result, axis=1) <= 1e-12):
        raise ValueError("Invalid feature after soft attenuation")
    faiss.normalize_L2(result)
    return result


class SoftAttenuationIndex:
    def __init__(self, bank, device):
        self.mean, self.directions = fit_directions(bank)
        self.index = ExactGPUIndex(attenuate(bank, self.mean, self.directions), device)

    def search(self, queries, k=1):
        return self.index.search(attenuate(queries, self.mean, self.directions), k)


class SoftAttenuationInspector(OASInspector):
    def fit_metric(self, bank):
        index = SoftAttenuationIndex(bank, self.device)
        return index, {"pca_directions": DIRECTIONS, "attenuation": STRENGTH, "unit_norm": True}
