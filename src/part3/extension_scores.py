"""Fixed spatial and matched-appearance extensions; no backbone training."""
import numpy as np


def edge_diffusion(scores, features, mask, steps=2, restart=.5, temperature=.1):
    scores = np.asarray(scores, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    features = np.asarray(features, dtype=np.float32)
    if (scores.shape != mask.shape or features.shape[:2] != scores.shape
            or features.ndim != 3 or not np.isfinite(scores).all()
            or not np.isfinite(features).all() or np.any(scores < 0)):
        raise ValueError('Invalid grid, feature or score data')
    if steps < 0 or not 0 <= restart <= 1 or temperature <= 0:
        raise ValueError('Invalid diffusion parameters')
    h,w = scores.shape
    edges = []
    for dy,dx in [(0,1),(0,-1),(1,0),(-1,0)]:
        a = (slice(max(0,dy),min(h,h+dy)),slice(max(0,dx),min(w,w+dx)))
        b = (slice(max(0,-dy),min(h,h-dy)),slice(max(0,-dx),min(w,w-dx)))
        cosine = np.clip(np.sum(features[a]*features[b], axis=-1), -1, 1)
        weight = np.exp((cosine-1)/temperature)*mask[a]*mask[b]
        edges.append((a,b,weight))
    original = np.where(mask, scores, 0)
    current = original.copy()
    for _ in range(steps):
        total, denominator = np.zeros_like(scores), np.zeros_like(scores)
        for a,b,weight in edges:
            total[a] += weight*current[b]
            denominator[a] += weight
        average = np.divide(total,denominator,out=current.copy(),where=denominator>0)
        current = np.where(mask,restart*original+(1-restart)*average,0)
    return current.astype('float32')


def peak_preserving_diffusion(scores, features, mask):
    """Keep original peaks while adding fixed feature-guided neighbor support."""
    diffused = edge_diffusion(scores, features, mask)
    return np.where(mask, np.maximum(scores, diffused), 0).astype('float32')


def local_window_score(scores):
    """Maximum mean of a contiguous 2x2 patch window; no map modification."""
    grid = np.asarray(scores, dtype=np.float64)
    if grid.ndim != 2 or min(grid.shape) < 2 or not np.isfinite(grid).all():
        raise ValueError('Expected a finite patch grid of at least 2x2')
    return float((grid[:-1, :-1] + grid[1:, :-1]
                  + grid[:-1, 1:] + grid[1:, 1:]).max() / 4)


def appearance_descriptors(image, grid):
    """Per-patch Lab mean/std and gradient magnitude mean/std, aligned to ViT."""
    import cv2
    from PIL import Image
    from src.part3.multiscale import resize_shape
    image = np.asarray(image, dtype=np.uint8)
    shape = resize_shape(*image.shape[:2],672)
    rgb = np.asarray(Image.fromarray(image).resize((shape[1],shape[0]),Image.Resampling.BICUBIC),dtype='float32')/255
    h,w = grid
    if shape[0]//14 != h or shape[1]//14 != w:
        raise ValueError('Appearance geometry differs from feature grid')
    rgb = rgb[:h*14,:w*14]
    lab = cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)/8
    gy = cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)/8
    grad = np.sqrt(gx*gx+gy*gy)
    blocks = lab.reshape(h,14,w,14,3)
    gblocks = grad.reshape(h,14,w,14)
    desc = np.concatenate([blocks.mean((1,3)),blocks.std((1,3)),
                           gblocks.mean((1,3))[...,None],gblocks.std((1,3))[...,None]],axis=-1)
    return desc.reshape(-1,8).astype('float32')


def appearance_distance(query, reference, scale):
    query, reference, scale = [np.asarray(x,dtype=np.float32) for x in (query,reference,scale)]
    if query.shape != reference.shape or query.ndim!=2 or scale.shape!=(query.shape[1],):
        raise ValueError('Invalid appearance descriptors')
    if any(not np.isfinite(x).all() for x in (query,reference,scale)) or (scale<=0).any():
        raise ValueError('Invalid reference appearance scale')
    return np.mean(((query-reference)/scale)**2,axis=1).astype('float32')
