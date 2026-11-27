from pathlib import Path
import numpy as np
import cv2


def _sample(rng, h=480, w=480):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    horizon = int(h * rng.uniform(0.25, 0.45))
    img[:horizon] = rng.integers(20, 120, size=(horizon, w, 3), dtype=np.uint8)
    g = rng.integers(60, 180, size=(h - horizon, w), dtype=np.uint8)
    img[horizon:, :, 0] = (g * 0.25).astype(np.uint8)
    img[horizon:, :, 1] = g
    img[horizon:, :, 2] = (g * 0.25).astype(np.uint8)
    mask[horizon:] = 255
    for _ in range(int(rng.integers(2, 5))):
        y = int(rng.integers(horizon + 5, h - 5))
        t = int(rng.integers(2, 5))
        img[y:y + t, :] = rng.integers(200, 255)
        mask[y:y + t, :] = 127
    for _ in range(int(rng.integers(1, 3))):
        x = int(rng.integers(10, w - 10))
        t = int(rng.integers(2, 5))
        img[horizon:, x:x + t] = rng.integers(200, 255)
        mask[horizon:, x:x + t] = 127
    return img, np.stack([mask, mask, mask], axis=-1)


def write_split(out_root: Path, n: int, seed: int):
    out_root = Path(out_root)
    img_dir = out_root / 'images'
    seg_dir = out_root / 'segmentations'
    img_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        rng = np.random.default_rng(seed + i)
        img, mask = _sample(rng)
        stem = f'debug_{i:04d}'
        cv2.imwrite(str(img_dir / f'{stem}.jpg'), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(seg_dir / f'{stem}.png'), mask)
