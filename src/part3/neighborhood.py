"""Rerank the five nearest appearance matches by 3×3 patch context."""
import cv2
import faiss
import numpy as np
import torch

from src.part2.gpu_index import ExactGPUIndex
from src.part2.inspector import AnomalyDINOInspector

CANDIDATES = 5
CONTEXT_WEIGHT = 0.25


def contextual_descriptors(features, grid, mask):
    height, width = grid
    feature_grid = features.reshape(height, width, -1)
    # The pool includes the center and only real cells at the border.
    # L2 normalization cancels the position-dependent divisor of the box average.
    context = np.empty_like(feature_grid)
    for start in range(0, feature_grid.shape[2], 128):
        channel_slice = slice(start, start + 128)
        context[:, :, channel_slice] = cv2.boxFilter(
            feature_grid[:, :, channel_slice], -1, (3, 3), normalize=False,
            borderType=cv2.BORDER_CONSTANT
        ).reshape(height, width, -1)
    return np.concatenate((features[mask], context.reshape(features.shape)[mask]), axis=1)


def normalize_views(descriptors):
    appearance, context = [np.ascontiguousarray(block, dtype=np.float32)
                           for block in np.split(descriptors, 2, axis=1)]
    faiss.normalize_L2(appearance)
    faiss.normalize_L2(context)
    return appearance, context


class NeighborhoodIndex(ExactGPUIndex):
    def __init__(self, bank, context_bank, device="cuda:0", chunk_size=8192):
        super().__init__(bank, device, chunk_size)
        self.context_bank = torch.from_numpy(context_bank).to(device)

    @torch.inference_mode()
    def rerank(self, appearance, context):
        if len(appearance) == 0:
            return np.empty(0, dtype=np.float32)
        query = torch.from_numpy(appearance).to(self.device)
        query_norms = (query * query).sum(dim=1, keepdim=True)
        k = min(CANDIDATES, self.ntotal)
        best = torch.empty((len(query), 0), device=self.device)
        ids = torch.empty((len(query), 0), device=self.device, dtype=torch.long)
        for begin in range(0, self.ntotal, self.chunk_size):
            end = min(begin + self.chunk_size, self.ntotal)
            scores, indices = self._distances(query, query_norms, begin, end).topk(
                min(k, end - begin), dim=1, largest=False
            )
            choices = torch.cat((ids, indices + begin), dim=1)
            merged = torch.cat((best, scores), dim=1)
            best, order = merged.topk(min(k, merged.shape[1]), dim=1, largest=False)
            ids = choices.gather(1, order)
        query_context = torch.from_numpy(context).to(self.device)
        context_error = (query_context[:, None] - self.context_bank[ids]).square().sum(dim=-1)
        combined = (1 - CONTEXT_WEIGHT) * best + CONTEXT_WEIGHT * context_error
        return combined.min(dim=1).values.cpu().numpy()


class NeighborhoodInspector(AnomalyDINOInspector):
    def reference_descriptors(self, features, grid, mask):
        return contextual_descriptors(features, grid, mask)

    def build_index(self, bank):
        appearance, context = normalize_views(bank)
        return NeighborhoodIndex(appearance, context, self.device)

    def search_distances(self, features, grid, mask):
        appearance, context = normalize_views(contextual_descriptors(features, grid, mask))
        return self.index.rerank(appearance, context)
