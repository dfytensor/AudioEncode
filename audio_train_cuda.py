"""
audio_train_cuda.py — 通用音频 VQ 码本 GPU 训练工具
=====================================================

使用 GPU 加速的 KMeans 聚类训练多尺度 VQ 码本。
支持可配置的 K 值、文件数量、段数上限等参数。

用法:
    python audio_train_cuda.py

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
import argparse

import numpy as np
import torch
import soundfile as sf

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = r"D:\audios"
ALL_SCALES = [200, 400, 800, 1600]
TRAIN_STRIDE = 160
DEVICE = "cuda"

print(f"[GPU] {torch.cuda.get_device_name(0)}")
print(f"[torch] {torch.__version__}  CUDA {torch.version.cuda}")


def find_wav_files(audio_dir, max_count=3000):
    paths = []
    for dirpath, _, filenames in os.walk(audio_dir):
        for fn in filenames:
            if fn.lower().endswith(".wav"):
                paths.append(os.path.join(dirpath, fn))
    np.random.seed(42)
    np.random.shuffle(paths)
    paths = paths[:max_count]
    print(f"[data] found and using {len(paths)} WAV files")
    return paths


def load_segments(wav_paths, seg_len, stride, max_segments):
    segments = []
    total = len(wav_paths)
    for i, path in enumerate(wav_paths):
        if len(segments) >= max_segments:
            break
        try:
            data, sr = sf.read(path, dtype="int16")
            if data.ndim > 1:
                data = data.mean(axis=1).astype(np.int16)
            data = data.astype(np.float32)
            n = len(data)
            for j in range(0, n - seg_len + 1, stride):
                segments.append(data[j:j + seg_len])
                if len(segments) >= max_segments:
                    break
        except Exception:
            pass
        if (i + 1) % 500 == 0 or i == total - 1:
            print(f"    loading: {i+1}/{total} files, {len(segments)} segments")
            sys.stdout.flush()
    if not segments:
        print(f"[warn] no segments extracted for L={seg_len}!")
        return np.zeros((1, seg_len), dtype=np.float32)
    arr = np.array(segments, dtype=np.float32)
    del segments
    gc.collect()
    print(f"    total {len(arr)} segments for L={seg_len} (stride={stride})")
    return arr


def gpu_kmeans(X_np, K, max_iter=80):
    N, D = X_np.shape
    print(f"[GPU KMeans] N={N} D={D} K={K} max_iter={max_iter}")
    torch.manual_seed(42)
    n_init = min(K * 10, N)
    idx = np.random.choice(N, n_init, replace=False)
    init = torch.from_numpy(X_np[idx]).to(DEVICE)
    centroids = init[torch.randperm(n_init)[:K]].clone()
    del init
    torch.cuda.empty_cache()

    t0 = time.time()
    for it in range(max_iter):
        sums = torch.zeros(K, D, device=DEVICE)
        counts = torch.zeros(K, device=DEVICE)
        for i in range(0, N, 50000):
            end = min(i + 50000, N)
            B = torch.from_numpy(X_np[i:end]).to(DEVICE)
            dists = torch.cdist(B, centroids)
            a = dists.argmin(dim=1)
            ones = torch.ones(B.shape[0], device=DEVICE)
            counts.scatter_add_(0, a, ones)
            sums.scatter_add_(0, a.unsqueeze(1).expand(-1, D), B)
            del B, dists
        dead = (counts == 0).sum().item()
        mask = counts > 0
        new_c = torch.where(
            mask.unsqueeze(1),
            sums / counts.unsqueeze(1).clamp(min=1),
            centroids,
        )
        if dead > 0:
            di = torch.where(counts == 0)[0]
            new_c[di] = (
                torch.from_numpy(X_np[np.random.choice(N, len(di), replace=False)])
                .to(DEVICE)
                .float()
            )
        changed = (new_c != centroids).sum().item()
        centroids = new_c
        if (it + 1) % 10 == 0 or it == max_iter - 1:
            elapsed = time.time() - t0
            print(f"    iter {it+1}/{max_iter}  changed={changed}  dead={dead}  {elapsed:.1f}s")
        if changed == 0 and dead == 0:
            print(f"    converged at iter {it+1}")
            break
        torch.cuda.empty_cache()

    elapsed = time.time() - t0
    print(f"[train] done {elapsed:.1f}s")
    return centroids.cpu().numpy().astype(np.float32)


def evaluate_codebook(cb, X, K, sample_size=50000):
    N = len(X)
    if N == 0:
        return {"utilization": 0, "avg_psnr": 0}
    cb_sq = np.sum(cb ** 2, axis=1)
    X_sample = X[np.random.choice(N, min(N, sample_size), replace=False)]
    cross = X_sample @ cb.T
    dists = np.sum(X_sample ** 2, axis=1)[:, None] + cb_sq[None, :] - 2 * cross
    idx = np.argmin(dists, axis=1)
    mse = np.mean((X_sample - cb[idx]) ** 2)
    psnr = 20 * math.log10(32767.0 / max(math.sqrt(mse), 1e-8))
    counts = np.bincount(idx, minlength=K)
    dead = int(np.sum(counts == 0))
    used = int(np.sum(counts > 0))
    print(f"[eval] PSNR={psnr:.2f}dB  utilization={used/K*100:.1f}% ({used}/{K})  dead={dead}")
    return {"utilization": used / K * 100, "avg_psnr": psnr, "used": used, "dead": dead}


def save_codebook(cb, seg_len, K, output_dir=None):
    if output_dir is None:
        output_dir = WORK_DIR
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"audio_codebook_L{seg_len}_K{K}.npz")
    np.savez_compressed(path, codebook=cb, seg_len=seg_len, K=K)
    size_mb = os.path.getsize(path) / 1024 / 1024
    print(f"[save] {path} ({size_mb:.1f}MB)")


def main():
    K = 16384
    max_files = 2000
    max_segments = 300_000
    max_iter = 80

    print("=" * 60)
    print(f"Audio VQ Codebook Training (CUDA)")
    print(f"  K={K}  stride={TRAIN_STRIDE}")
    print(f"  scales={sorted(ALL_SCALES, reverse=True)}")
    print(f"  max_files={max_files}  max_segments={max_segments}")
    print("=" * 60)

    wav_paths = find_wav_files(AUDIO_DIR, max_files)

    for seg_len in sorted(ALL_SCALES, reverse=True):
        print(f"\n{'='*60}")
        print(f"Training L={seg_len}  K={K}")
        print(f"{'='*60}")

        segments = load_segments(wav_paths, seg_len, TRAIN_STRIDE, max_segments)
        X = segments.reshape(len(segments), -1).astype(np.float32)
        del segments
        gc.collect()

        actual_K = min(K, len(X))
        cb = gpu_kmeans(X, actual_K, max_iter)
        evaluate_codebook(cb, X, actual_K)
        save_codebook(cb, seg_len, actual_K)

        del X
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n{'='*60}")
    print("All training complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
