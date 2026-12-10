"""ANoCo-inspired scoring on the existing unit-normalized fusion descriptors."""
import faiss
import numpy as np
import torch
from torch.nn import functional as F

from src.part2.gpu_index import ExactGPUIndex
from src.part2.inspector import AnomalyDINOInspector, image_score
from src.part3.multiscale import attach_multiscale

NEIGHBORS = 5
ANCHOR_WEIGHT = 1.0
METHODS = ("mean_5nn", "anoco_adapted")


def graph_score(query, references, similarities):
    anchor = references[:, :1, :]
    agreement = (anchor * references).sum(dim=-1)
    keep = agreement > similarities[:, :1]
    keep[:, 0] = True
    prefix = keep.cumprod(dim=1)
    weights = similarities.clamp_min(0) * prefix
    drift = (weights[..., None] * (references - query[:, None])).sum(dim=1)
    drift /= ANCHOR_WEIGHT + weights.sum(dim=1, keepdim=True)
    updated = query + drift
    angle = (1 - F.cosine_similarity(updated, query, dim=1)).clamp_min(0)
    return drift.square().sum(dim=1) * angle


class SharedNeighborIndex(ExactGPUIndex):
    @torch.inference_mode()
    def score_both(self, features):
        if len(features) == 0:
            return np.empty((len(METHODS), 0), dtype=np.float32)
        query = torch.from_numpy(features).to(self.device)
        norms = query.square().sum(dim=1, keepdim=True)
        k = min(NEIGHBORS, self.ntotal)
        best = query.new_empty((len(query), 0))
        ids = torch.empty((len(query), 0), device=self.device, dtype=torch.long)
        for start in range(0, self.ntotal, self.chunk_size):
            end = min(start + self.chunk_size, self.ntotal)
            distances = query @ self.bank[start:end].T
            distances.mul_(-2).add_(norms).add_(self.norms[start:end]).clamp_(min=0)
            scores, neighbors = distances.topk(min(k, end - start), largest=False, dim=1)
            best = torch.cat((best, scores), dim=1)
            ids = torch.cat((ids, neighbors + start), dim=1)
            best, order = best.topk(min(k, best.shape[1]), largest=False, sorted=True, dim=1)
            ids = ids.gather(1, order)
        result = torch.stack((best.mean(dim=1) / 2, graph_score(query, self.bank[ids], 1 - best / 2)))
        return result.cpu().numpy()


class PairedInspector(AnomalyDINOInspector):
    def __init__(self, upstream, dinov2_repo, weights, device):
        super().__init__(upstream, dinov2_repo, weights, device, resolution=672, knn_backend="torch-gpu")
        attach_multiscale(self.backbone)
        self.backbone.model.requires_grad_(False)

    def fit_references(self, paths, seed=0):
        super().fit_references(paths, seed)
        bank = self.index.bank.cpu().numpy()
        self.index = SharedNeighborIndex(bank, self.device)

    @torch.inference_mode()
    def predict_both(self, path):
        image = self.read_rgb(path)
        tensor, grid = self.backbone.prepare_image(image)
        features = self.backbone.extract_features(tensor)
        mask = np.asarray(self.backbone.compute_background_mask(
            features, grid, threshold=10, masking_type=True
        ), dtype=bool).reshape(-1)
        foreground = np.ascontiguousarray(features[mask], dtype=np.float32)
        faiss.normalize_L2(foreground)
        scores = np.zeros((len(METHODS), len(mask)), dtype=np.float32)
        scores[:, mask] = self.index.score_both(foreground)
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite patch scores: {path}")
        return scores.reshape(len(METHODS), *grid), [image_score(row) for row in scores], image.shape
