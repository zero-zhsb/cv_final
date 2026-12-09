"""Reference-only local PCA residuals and feature-cluster density correction.

The sampling stream matches the published frozen_bf study. Neither queries nor
calibration images participate in fitting. This is an adaptation of subspace
modeling, not a reproduction of the full LocalSubspaceAD configuration.
"""
import numpy as np


def pca_basis(x, variance=.99):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 2 or not np.isfinite(x).all() or not 0 < variance < 1:
        raise ValueError('Require finite reference matrix and variance in (0,1)')
    mean = x.mean(0)
    centered = x-mean
    values, vectors = np.linalg.eigh(centered.T @ centered / (len(x)-1))
    values = np.maximum(values[::-1], 0)
    rank = int(np.searchsorted(np.cumsum(values), variance*values.sum())+1)
    rank = max(1, min(rank, x.shape[1]-1, len(x)-1))
    return mean.astype('float32'), vectors[:, ::-1][:, :rank].astype('float32')


def fit_local_statistics(bank, seed=0, clusters=8, sample_cap=16000):
    from sklearn.cluster import MiniBatchKMeans
    bank = np.asarray(bank, dtype=np.float32)
    if bank.ndim != 2 or len(bank) < clusters or not np.isfinite(bank).all():
        raise ValueError('Insufficient or invalid reference features')
    rng = np.random.default_rng(seed)
    # Replay the projection draw that preceded subset selection in the study.
    # No projected features, coreset, foreground bank or synthetic head is built.
    rng.normal(size=(bank.shape[1], 32))
    subset = bank[rng.choice(len(bank), min(sample_cap, len(bank)), replace=False)]
    model = MiniBatchKMeans(n_clusters=clusters, random_state=seed, n_init=3,
                           batch_size=1024).fit(subset)
    assignments = model.predict(subset)
    radii, bases = [], []
    for i, center in enumerate(model.cluster_centers_):
        group = subset[assignments == i]
        radii.append(float(np.sqrt(np.mean(np.sum((group-center)**2, axis=1)))) if len(group) else 1.)
        if len(group) >= 4:
            bases.append(pca_basis(group))
    if not bases:
        raise ValueError('No cluster has enough normal reference patches')
    return {'centers': model.cluster_centers_.astype('float32'),
            'radii': np.maximum(radii, .01), 'bases': bases,
            'sample_count': len(subset), 'seed': seed}


def residual_energy(query, mean, basis):
    query = np.asarray(query, dtype=np.float32)
    centered = query-mean
    return np.maximum(np.sum(centered**2, axis=1)-np.sum((centered @ basis)**2, axis=1), 0)


def compose_score(nearest, residual, radius, mode):
    if mode not in {'nn_subspace', 'density', 'joint_density'}:
        raise ValueError('Unknown local-statistics scoring mode')
    nearest, residual, radius = [np.asarray(v) for v in (nearest, residual, radius)]
    if nearest.shape != residual.shape or nearest.shape != radius.shape:
        raise ValueError('Score component shapes differ')
    if any(not np.isfinite(v).all() for v in (nearest, residual, radius)):
        raise ValueError('Nonfinite score component')
    if (nearest < 0).any() or (residual < 0).any() or (radius <= 0).any():
        raise ValueError('Invalid distance or normal radius')
    if mode == 'nn_subspace':
        return np.sqrt(nearest*residual/2)
    corrected = nearest/radius
    return corrected if mode == 'density' else np.sqrt(corrected*residual/2)
