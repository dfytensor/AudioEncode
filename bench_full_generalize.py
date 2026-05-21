"""
bench_full_generalize.py — K=65536 分层+自适应 RVQ 泛化能力测试
================================================================

从大规模音频数据集中随机采样，评估编码器的泛化性能。
使用 3 个不同随机种子，每个种子测试 200 条音频。

指标:
    - PSNR (峰值信噪比)
    - SI-SDR (尺度不变信号失真比)
    - BPS (每样本比特数)
    - tok/s (每秒 token 数)
    - 压缩比

用法:
    python bench_full_generalize.py

输入:
    bigK_pca_L200_P48_K65536.npz  — L=200 PCA+VQ 码本
    bigK_pca_L800_P128_K65536.npz  — L=800 PCA+VQ 码本
"""

import os
import sys
import math
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio_encode import batch_nearest, segment_psnr

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = r"D:\audios"

K = 65536
SCALES = [800, 200]
SORTED_SCALES = sorted(SCALES, reverse=True)
MIN_SCALE = 200
SELECT_THRESHOLD = 35
RVQ_MAX_LEVELS = 5
RVQ_SEG_TARGET = 40
SEEDS = [123, 456, 789]
SAMPLES_PER_SEED = 200

vocab = {800: {"start": 0, "end": K}, 200: {"start": K, "end": 2 * K}}
vocab["total"] = 2 * K
bits = math.ceil(math.log2(2 * K))

print(f"[model] K={K} L={'+'.join(str(s) for s in SORTED_SCALES)} adaptive RVQ max={RVQ_MAX_LEVELS} seg>={RVQ_SEG_TARGET}")
print(f"[config] bits={bits}  vocab={vocab['total']}")

bigK = {}
for fn in sorted(os.listdir(WORK_DIR)):
    if not fn.startswith("bigK_pca_L") or not fn.endswith(".npz"):
        continue
    d = np.load(fn)
    sl = int(d["seg_len"])
    if sl in SCALES:
        bigK[sl] = {"W": d["W"], "mean": d["mean"], "cb": d["codebook"]}

paths = []
for dp, _, fns in os.walk(AUDIO_DIR):
    for fn in fns:
        if fn.lower().endswith(".wav"):
            paths.append(os.path.join(dp, fn))
print(f"[data] {len(paths)} files total")


def eval_codec(audio, recon):
    mse = np.mean((audio - recon) ** 2)
    psnr = 20 * math.log10(32767.0 / max(math.sqrt(mse), 1e-8))
    ref, est = audio.astype(np.float64), recon.astype(np.float64)
    rz, ez = ref - ref.mean(), est - est.mean()
    t = (np.dot(ez, rz) / max(np.dot(rz, rz), 1e-30)) * rz
    n = ez - t
    si = 10.0 * np.log10(max(np.dot(t, t) / max(np.dot(n, n), 1e-30), 1e-30))
    return psnr, si


def encode_file(audio, sr):
    N = len(audio)
    if N < 800:
        return None
    pad = (MIN_SCALE - N % MIN_SCALE) % MIN_SCALE
    ap = np.concatenate([audio, np.zeros(pad, dtype=np.float32)]) if pad else audio.copy()
    NP = len(ap)

    sp, si_map = {}, {}
    for sc in SORTED_SCALES:
        cb_pca = bigK[sc]["cb"]
        W, mn = bigK[sc]["W"], bigK[sc]["mean"]
        npos = NP - sc + 1
        if npos <= 0:
            continue
        positions = list(range(0, npos, MIN_SCALE))
        segs = np.zeros((len(positions), sc), dtype=np.float32)
        for i, p in enumerate(positions):
            segs[i] = ap[p:p + sc]
        spca = (segs - mn) @ W
        indices = batch_nearest(spca, cb_pca)
        rpca = cb_pca[indices]
        rorig = rpca @ W.T + mn
        psnrs = segment_psnr(segs, rorig)
        sp[sc] = {p: float(psnrs[i]) for i, p in enumerate(positions)}
        si_map[sc] = {p: int(indices[i]) for i, p in enumerate(positions)}

    tokens = []
    rvq_counts = []
    recon = np.zeros(NP, dtype=np.float32)
    p = 0
    while p < NP:
        chosen = None
        for sc in SORTED_SCALES:
            if p + sc > NP:
                continue
            if p in sp.get(sc, {}) and sp[sc][p] >= SELECT_THRESHOLD:
                chosen = sc
                break
        if chosen is None:
            chosen = MIN_SCALE
        idx = si_map[chosen][p]
        cb_pca = bigK[chosen]["cb"]
        W, mn = bigK[chosen]["W"], bigK[chosen]["mean"]
        seg_orig = ap[p:p + chosen]
        seg_pca = cb_pca[idx].copy()
        tokens.append(vocab[chosen]["start"] + idx)
        recon_pca = seg_pca.copy()
        residual_pca = (seg_orig - mn) @ W - recon_pca
        rvq = 0
        for lev in range(RVQ_MAX_LEVELS):
            ri = int(batch_nearest(residual_pca.reshape(1, -1), cb_pca)[0])
            recon_pca += cb_pca[ri]
            residual_pca -= cb_pca[ri]
            tokens.append(vocab[chosen]["start"] + ri)
            rvq += 1
            r_seg = recon_pca @ W.T + mn
            mse_seg = np.mean((seg_orig - r_seg) ** 2)
            if 20 * math.log10(32767.0 / max(math.sqrt(mse_seg), 1e-8)) >= RVQ_SEG_TARGET:
                break
        rvq_counts.append(rvq)
        seg = recon_pca @ W.T + mn
        al = min(chosen, NP - p)
        recon[p:p + al] = seg[:al]
        p += chosen

    recon = recon[:N]
    psnr, si = eval_codec(audio, recon)
    bps = len(tokens) * bits / N
    tps = len(tokens) / (N / sr)
    return {
        "psnr": psnr, "si": si, "bps": bps, "tps": tps,
        "tokens": len(tokens), "duration": N / sr,
        "n_segs": len(rvq_counts), "avg_rvq": np.mean(rvq_counts),
    }


def _duration_key(dur):
    if dur < 1:
        return "<1s"
    if dur < 5:
        return "1-5s"
    if dur < 30:
        return "5-30s"
    return ">30s"


PSNR_BINS = [(0, 30), (30, 35), (35, 37), (37, 40), (40, 50), (50, 100)]


for seed in SEEDS:
    np.random.seed(seed)
    sample = np.random.choice(len(paths), min(SAMPLES_PER_SEED, len(paths)), replace=False)
    test_paths = [paths[i] for i in sample]

    all_p, all_si, all_b, all_tps, all_rvq = [], [], [], [], []
    sr_groups = {}
    dur_groups = {}
    t0 = time.time()
    n_ok, n_skip = 0, 0

    for path in test_paths:
        try:
            data, sr = sf.read(path, dtype="int16")
            if data.ndim > 1:
                data = data.mean(axis=1).astype(np.int16)
            audio = data.astype(np.float32)
            if len(audio) < 800:
                n_skip += 1
                continue
            r = encode_file(audio, sr)
            if r is None:
                n_skip += 1
                continue
            all_p.append(r["psnr"])
            all_si.append(r["si"])
            all_b.append(r["bps"])
            all_tps.append(r["tps"])
            all_rvq.append(r["avg_rvq"])
            n_ok += 1

            sr_key = f"{sr}Hz"
            if sr_key not in sr_groups:
                sr_groups[sr_key] = {"p": [], "si": [], "b": [], "t": []}
            sr_groups[sr_key]["p"].append(r["psnr"])
            sr_groups[sr_key]["si"].append(r["si"])
            sr_groups[sr_key]["b"].append(r["bps"])
            sr_groups[sr_key]["t"].append(r["tps"])

            dur_key = _duration_key(r["duration"])
            if dur_key not in dur_groups:
                dur_groups[dur_key] = {"p": [], "si": [], "b": [], "t": []}
            dur_groups[dur_key]["p"].append(r["psnr"])
            dur_groups[dur_key]["si"].append(r["si"])
            dur_groups[dur_key]["b"].append(r["bps"])
            dur_groups[dur_key]["t"].append(r["tps"])

            if n_ok % 50 == 0:
                elapsed = time.time() - t0
                print(f"  {n_ok}/{len(test_paths)} done ({elapsed:.1fs)")
        except Exception:
            n_skip += 1

    elapsed = time.time() - t0
    print(f"\n=== Seed={seed}: {len(test_paths)} files tested, {n_ok} ok, {n_skip} skipped ({elapsed:.1fs}) ===")

    if all_p:
        print(f"\nOverall:")
        print(f"  PSNR={np.mean(all_p):.2f}+/-{np.std(all_p):.2f}  median={np.median(all_p):.2f}  range=[{np.min(all_p):.1f}, {np.max(all_p):.1f}]")
        print(f"  SI-SDR={np.mean(all_si):.2f}+/-{np.std(all_si):.2f}")
        print(f"  BPS={np.mean(all_b):.4f}+/-{np.std(all_b):.4f}  tok/s={np.mean(all_tps):.0f}+/-{np.std(all_tps):.0f}")
        print(f"  ratio={int(16/max(np.mean(all_b),0.001))}:1  avg_rvq={np.mean(all_rvq):.1f}")

        print(f"\n  PSNR distribution:")
        for lo, hi in PSNR_BINS:
            n = sum(1 for p in all_p if lo <= p < hi)
            pct = n / len(all_p) * 100
            bar = "#" * int(pct / 2)
            print(f"    {lo:2d}-{hi:2d}dB: {n:4d} ({pct:5.1f}%) {bar}")

        print(f"\n  By sample rate:")
        print(f"    {'SR':>8s}  {'N':>5s}  {'PSNR':>7s}  {'SI-SDR':>7s}  {'tok/s':>7s}  {'ratio':>7s}")
        for key in sorted(sr_groups.keys()):
            g = sr_groups[key]
            n = len(g["p"])
            ap, asi, at, ab = np.mean(g["p"]), np.mean(g["si"]), np.mean(g["t"]), np.mean(g["b"])
            print(f"    {key:>8s}  {n:5d}  {ap:6.2f}dB  {asi:6.2f}dB  {at:7.0f}  {int(16/max(ab,0.001)):3d}:1")

        print(f"\n  By duration:")
        print(f"    {'dur':>8s}  {'N':>5s}  {'PSNR':>7s}  {'SI-SDR':>7s}  {'tok/s':>7s}  {'ratio':>7s}")
        for key in ["<1s", "1-5s", "5-30s", ">30s"]:
            if key not in dur_groups:
                continue
            g = dur_groups[key]
            n = len(g["p"])
            ap, asi, at, ab = np.mean(g["p"]), np.mean(g["si"]), np.mean(g["t"]), np.mean(g["b"])
            print(f"    {key:>8s}  {n:5d}  {ap:6.2f}dB  {asi:6.2f}dB  {at:7.0f}  {int(16/max(ab,0.001)):3d}:1")
    print()
