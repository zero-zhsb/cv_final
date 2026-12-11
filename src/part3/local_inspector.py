"""Live frozen multiscale inspection with local normal-statistics scores."""
import time
import numpy as np
import torch

from src.part2.inspector import AnomalyDINOInspector, image_score
from src.part3.multiscale import attach_multiscale
from src.part3.local_statistics import fit_local_statistics, compose_score


def component_evidence(features, index, centers, bases, radii, device):
    nearest, _ = index.search(features, k=1)
    query = torch.as_tensor(features, device=device)
    clusters = torch.cdist(query, centers).argmin(1).cpu().numpy()
    energies = []
    for mean, basis in bases:
        centered = query - mean
        energies.append(((centered*centered).sum(1)-((centered @ basis)**2).sum(1)).clamp(min=0))
    residual = torch.stack(energies).min(0).values.cpu().numpy()
    return nearest.reshape(-1) / 2, residual, radii[clusters]



class LocalStatisticsInspector(AnomalyDINOInspector):
    def __init__(self, *args, mode='joint_density', image_aggregation='top1', **kwargs):
        if mode not in {'nn_subspace', 'density', 'joint_density', 'joint_density_peak'}:
            raise ValueError('Unknown local-statistics scoring mode')
        if image_aggregation not in {'top1', 'local2x2'}:
            raise ValueError('Unknown image aggregation')
        super().__init__(*args, resolution=672, **kwargs)
        attach_multiscale(self.backbone)
        self.backbone.model.requires_grad_(False)
        self.mode = mode
        self.image_aggregation = image_aggregation
        self.statistics = None
        self.fit_details = {}

    def fit_references(self, paths, seed=0):
        self.synchronize()
        start = time.perf_counter()
        super().fit_references(paths, seed)
        bank = (self.index.bank.detach().cpu().numpy() if self.knn_backend == 'torch-gpu'
                else self.index.reconstruct_n(0, self.index.ntotal))
        self.statistics = fit_local_statistics(bank, seed)
        self.centers = torch.as_tensor(self.statistics['centers'], device=self.device)
        self.bases = [(torch.as_tensor(m, device=self.device), torch.as_tensor(v, device=self.device))
                      for m,v in self.statistics['bases']]
        self.fit_details = {'mode': self.mode, 'image_aggregation': self.image_aggregation, 'reference_count': len(paths),
                            'bank_patches': len(bank), 'sample_count': self.statistics['sample_count'],
                            'cluster_count': len(self.statistics['centers']), 'pca_variance': .99,
                            'ranks': [v.shape[1] for _,v in self.statistics['bases']],
                            'radius_floor': .01, 'backbone_frozen': True}
        self.synchronize()
        self.bank_ms = (time.perf_counter()-start)*1000

    def prepare_query(self, image):
        tensor, grid = self.backbone.prepare_image(image)
        raw = self.backbone.extract_features(tensor).astype('float32')
        mask = np.asarray(self.backbone.compute_background_mask(
            raw, grid, threshold=10, masking_type=True), dtype=bool).reshape(-1)
        raw = np.ascontiguousarray(raw/np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12))
        return raw[mask], mask, grid, list(tensor.shape[1:])


    def score_components(self, features):
        return component_evidence(features, self.index, self.centers, self.bases,
                                  self.statistics['radii'], self.device)


    @torch.inference_mode()
    def predict(self, path, render_map=True):
        if self.statistics is None:
            raise RuntimeError('Fit normal references before prediction')
        self.synchronize()
        start = time.perf_counter()
        image = self.read_rgb(path)
        tensor, grid = self.backbone.prepare_image(image)
        raw = self.backbone.extract_features(tensor).astype('float32')
        mask = np.asarray(self.backbone.compute_background_mask(
            raw, grid, threshold=10, masking_type=True), dtype=bool).reshape(-1)
        raw = np.ascontiguousarray(raw/np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12))
        features = raw[mask]
        nearest, _ = self.index.search(features, k=1)
        query = torch.as_tensor(features, device=self.device)
        clusters = torch.cdist(query, self.centers).argmin(1).cpu().numpy()
        energies = []
        for mean, basis in self.bases:
            centered = query-mean
            energies.append(((centered*centered).sum(1)-((centered @ basis)**2).sum(1)).clamp(min=0))
        residual = torch.stack(energies).min(0).values.cpu().numpy()
        output = np.zeros(len(mask), dtype='float32')
        output[mask] = compose_score(nearest.reshape(-1)/2, residual,
                                     self.statistics['radii'][clusters],
                                     'joint_density' if self.mode == 'joint_density_peak' else self.mode)
        patch = output.reshape(grid)
        if self.mode == 'joint_density_peak':
            from src.part3.extension_scores import peak_preserving_diffusion
            patch = peak_preserving_diffusion(patch, raw.reshape(*grid, -1), mask.reshape(grid))
        if self.image_aggregation == 'local2x2':
            from src.part3.extension_scores import local_window_score
            score = local_window_score(patch)
        else:
            score = image_score(patch)
        self.synchronize()
        elapsed = (time.perf_counter()-start)*1000
        return {'score': score, 'patch_map': patch,
                'anomaly_map': self.utils.dists2map(patch, image.shape).astype('float32') if render_map else None,
                'inference_ms': elapsed, 'image_shape': list(image.shape[:2]),
                'spatial_shape': list(tensor.shape[1:])}
