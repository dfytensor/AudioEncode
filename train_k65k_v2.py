"""
train_k65k_v2.py — K=65536 多尺度音频码本训练 (GPU)
====================================================

使用 GPU 加速的 KMeans 聚类，在原始音频段上训练多尺度 VQ 码本。
训练完成后保存为 audio_codebook_L{seg_len}_K65536.npz。

用法:
    python train_k65k_v2.py

依赖:
    - torch (CUDA)
    - soundfile
    - numpy
"""

import os
import sys
import time
import gc
import math

import numpy as np
import torch
import soundfile as sf

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = r"D:\audios"
STRIDE = 160
DEVICE = "cuda"

CODEBOOK_SCALES = [
    (200,  2_000_000, 30_000, 80),
    (400,  1_500_000, 30_000, 80),
    (800,  1_000_000, 20_000, 80),
    (1600,   500_000, 20_000, 60),
]
K = 65536

print(f"[GPU] {torch.cuda.get_device_name(0)}")

paths = []
for dp, _, fns in os.walk(AUDIO_DIR):
    for fn in fns:
        if fn.lower().endswith(".wav"):
            paths.append(os.path.join(dp, fn))
print(f"[data] {len(paths)} files")


def load_segments(wav_paths, seg_len, stride, max_segs):
    segs = []
    for i, p in enumerate(wav_paths):
        if len(segs) >= max_segs:
            break
        try:
            data, sr = sf.read(p, dtype="int16")
            if data.ndim > 1:
                data = data.mean(axis=1).astype(np.int16)
            data = data.astype(np.float32)
            for j in range(0, len(data) - seg_len + 1, stride):
                segs.append(data[j:j + seg_len])
                if len(segs) >= max_segs:
                    break
        except Exception:
            pass
        if (i + 1) % 3000 == 0:
            print(f"    load {i+1}/{len(wav_paths)} segs={len(segs)}")
            sys.stdout.flush()
    arr = np.array(segs[:max_segs], dtype=np.float32)
    del segs
    gc.collect()
    print(f"    L={seg_len} total={len(arr)}")
    return arr


def gpu_kmeans(X_np, K, batch_size, max_iter, revival_iters=40, revival_rounds=2):
    N, D = X_np.shape
    print(f"  [KM] N={N} D={D} K={K} bs={batch_size}")
    torch.manual_seed(42)
    n_init = min(K * 10, N)
    idx = np.random.choice(N, n_init, replace=False)
    centroids = torch.from_numpy(X_np[idx]).to(DEVICE)[torch.randperm(n_init)[:K]].clone()
    torch.cuda.empty_cache()

    t0 = time.time()
    for it in range(max_iter):
        sums = torch.zeros(K, D, device=DEVICE)
        counts = torch.zeros(K, device=DEVICE)
        for i in range(0, N, batch_size):
            end = min(i + batch_size, N)
            B = torch.from_numpy(X_np[i:end]).to(DEVICE)
            dists = torch.cdist(B, centroids)
            a = dists.argmin(dim=1)
            counts.scatter_add_(0, a, torch.ones(B.shape[0], device=DEVICE))
            sums.scatter_add_(0, a.unsqueeze(1).expand(-1, D), B)
            del B, dists, a
        dead = (counts == 0).sum().item()
        mask = counts > 0
        new_c = torch.where(mask.unsqueeze(1), sums / counts.unsqueeze(1).clamp(min=1), centroids)
        if dead > 0:
            new_c[torch.where(counts == 0)[0]] = torch.from_numpy(
                X_np[np.random.choice(N, dead, replace=False)]
            ).to(DEVICE).float()
        changed = (new_c != centroids).sum().item()
        centroids = new_c
        del sums, counts, mask
        torch.cuda.empty_cache()
        if (it + 1) % 5 == 0 or it == max_iter - 1:
            print(f"    it {it+1}/{max_iter} chg={changed} dead={dead} {time.time()-t0:.0f}s")
            sys.stdout.flush()
        if changed == 0 and dead == 0:
            break

    for rnd in range(revival_rounds):
        torch.cuda.empty_cache()
        sn = min(N, 150_000)
        Xs = torch.from_numpy(X_np[np.random.choice(N, sn, replace=False)]).to(DEVICE)
        a = torch.cdist(Xs, centroids).argmin(dim=1)
        cnt = torch.zeros(K, device=DEVICE)
        cnt.scatter_add_(0, a, torch.ones(Xs.shape[0], device=DEVICE))
        dead_n = (cnt == 0).sum().item()
        print(f"  [revival] round {rnd+1} dead={dead_n}/{K}")
        if dead_n == 0:
            del Xs
            torch.cuda.empty_cache()
            break
        centroids[torch.where(cnt == 0)[0]] = torch.from_numpy(
            X_np[np.random.choice(N, dead_n, replace=False)]
        ).to(DEVICE).float()
        del Xs, a, cnt
        torch.cuda.empty_cache()
        for it2 in range(revival_iters):
            sums = torch.zeros(K, D, device=DEVICE)
            counts = torch.zeros(K, device=DEVICE)
            for i in range(0, N, batch_size):
                end = min(i + batch_size, N)
                B = torch.from_numpy(X_np[i:end]).to(DEVICE)
                dists = torch.cdist(B, centroids)
                a = dists.argmin(dim=1)
                counts.scatter_add_(0, a, torch.ones(B.shape[0], device=DEVICE))
                sums.scatter_add_(0, a.unsqueeze(1).expand(-1, D), B)
                del B, dists, a
            dead2 = (counts == 0).sum().item()
            new_c = torch.where(counts > 0, sums / counts.unsqueeze(1).clamp(min=1), centroids)
            if dead2 > 0:
                new_c[torch.where(counts == 0)[0]] = centroids[torch.where(counts == 0)[0]]
            centroids = new_c
            del sums, counts
            torch.cuda.empty_cache()
            if (it2 + 1) % 10 == 0:
                print(f"    rev it {it2+1}/{revival_iters} dead={dead2}")

    print(f"  total {time.time()-t0:.0f}s")
    return centroids.cpu().numpy().astype(np.float32)


def eval_codebook(cb, X, K, n=80_000):
    cb_sq = np.sum(cb ** 2, axis=1)
    s = X[np.random.choice(len(X), min(len(X), n), replace=False)]
    d = np.sum(s ** 2, axis=1)[:, None] + cb_sq[None, :] - 2 * s @ cb.T
    idx = np.argmin(d, axis=1)
    mse = np.mean((s - cb[idx]) ** 2)
    psnr = 20 * math.log10(32767.0 / max(math.sqrt(mse), 1e-8))
    cnt = np.bincount(idx, minlength=K)
    used = int(np.sum(cnt > 0))
    print(f"  PSNR={psnr:.2f}dB  used={used}/{K}({used/K*100:.1f}%)  dead={K-used}")
    return psnr


def train_scale(seg_len, K, max_segs, batch_size, max_iter):
    print(f"\n{'='*60}")
    print(f"L={seg_len}  K={K}  max_segs={max_segs}  bs={batch_size}")
    print(f"{'='*60}")
    path = os.path.join(WORK_DIR, f"audio_codebook_L{seg_len}_K{K}.npz")
    if os.path.exists(path):
        d = np.load(path)
        if d["seg_len"] == seg_len and d["K"] == K and os.path.getsize(path) > 1000:
            print(f"  already exists, skip")
            return
    X = load_segments(paths, seg_len, STRIDE, max_segs)
    cb = gpu_kmeans(X, K, batch_size, max_iter)
    eval_codebook(cb, X, K)
    np.savez_compressed(path, codebook=cb, seg_len=seg_len, K=K)
    print(f"  saved {path} ({os.path.getsize(path)/1024/1024:.0f}MB)")
    del X, cb
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    for seg_len, max_segs, bs, iters in CODEBOOK_SCALES:
        train_scale(seg_len, K, max_segs, bs, iters)
    print(f"\nALL DONE")
