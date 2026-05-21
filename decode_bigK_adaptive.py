"""
decode_bigK_adaptive.py — 分层+自适应 RVQ 编解码与试听
========================================================

对单条音频进行分层自适应编码，并导出试听 WAV 文件。
编码参数组合扫描 (seg_target × max_rvq)，找到接近 40dB 的最优配置。

用法:
    python decode_bigK_adaptive.py

输入:
    bigK_pca_L200_P48_K65536.npz  — L=200 PCA+VQ 码本
    bigK_pca_L800_P128_K65536.npz  — L=800 PCA+VQ 码本

输出:
    listen_bigK_adaptive_rvq.wav   — 解码试听文件
    listen_original.wav            — 原始音频副本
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

SOURCE_WAV = r"D:\audios\Expresso\splitted_conversation\ex01-ex02\default\ex01-ex02_default_001\009_speaker2_139s_167s.wav"
K = 65536
SCALES = [800, 200]
MIN_SCALE = 200
THRESHOLD = 35
SEG_TARGETS = [37, 40, 42]
MAX_RVQ_OPTIONS = [4, 6, 8]

bigK = {}
for fn in sorted(os.listdir(WORK_DIR)):
    if not fn.startswith("bigK_pca_L") or not fn.endswith(".npz"):
        continue
    d = np.load(fn)
    sl = int(d["seg_len"])
    if sl in SCALES:
        bigK[sl] = {"W": d["W"], "mean": d["mean"], "cb": d["codebook"]}

sorted_scales = sorted(bigK.keys(), reverse=True)
min_scale = min(bigK.keys())

vocab = {}
pos = 0
for s in sorted(scales):
    vocab[s] = {"start": pos, "end": pos + K}
    pos += K
vocab["total"] = pos
bits = math.ceil(math.log2(max(pos, 2)))
print(f"scales={sorted_scales}  K={K}  vocab={vocab['total']}  bits={bits}")

data, sr = sf.read(SOURCE_WAV, dtype="int16")
if data.ndim > 1:
    data = data.mean(axis=1).astype(np.int16)
audio = data.astype(np.float32)
N = len(audio)
print(f"source: {os.path.basename(SOURCE_WAV)}  dur={N/sr:.2f}s")


def encode_adaptive(audio_orig, thr, max_rvq, seg_target_psnr):
    N = len(audio_orig)
    pad = (min_scale - N % min_scale) % min_scale
    if pad:
        audio = np.concatenate([audio_orig, np.zeros(pad, dtype=np.float32)])
    else:
        audio = audio_orig.copy()
    NP = len(audio)

    sp, si_map = {}, {}
    for sc in sorted_scales:
        cb_pca = bigK[sc]["cb"]
        W, mn = bigK[sc]["W"], bigK[sc]["mean"]
        npos = NP - sc + 1
        if npos <= 0:
            continue
        positions = list(range(0, npos, min_scale))
        segs = np.zeros((len(positions), sc), dtype=np.float32)
        for i, p in enumerate(positions):
            segs[i] = audio[p:p + sc]
        spca = (segs - mn) @ W
        indices = batch_nearest(spca, cb_pca)
        rpca = cb_pca[indices]
        rorig = rpca @ W.T + mn
        psnrs = segment_psnr(segs, rorig)
        sp[sc] = {p: float(psnrs[i]) for i, p in enumerate(positions)}
        si_map[sc] = {p: int(indices[i]) for i, p in enumerate(positions)}

    tokens = []
    rvq_counts = []
    scale_log = []
    recon = np.zeros(NP, dtype=np.float32)
    p = 0
    while p < NP:
        chosen = None
        for sc in sorted_scales:
            if p + sc > NP:
                continue
            if p in sp.get(sc, {}) and sp[sc][p] >= thr:
                chosen = sc
                break
        if chosen is None:
            chosen = min_scale
        idx = si_map[chosen][p]
        cb_pca = bigK[chosen]["cb"]
        W, mn = bigK[chosen]["W"], bigK[chosen]["mean"]
        seg_orig = audio[p:p + chosen]
        seg_pca = cb_pca[idx].copy()
        tokens.append(vocab[chosen]["start"] + idx)
        scale_log.append(chosen)

        base_psnr = sp[chosen][p]
        rvq_used = 0
        if base_psnr < seg_target_psnr and max_rvq > 0:
            recon_pca = seg_pca.copy()
            residual_pca = (seg_orig - mn) @ W - recon_pca
            for lev in range(max_rvq):
                ri = int(batch_nearest(residual_pca.reshape(1, -1), cb_pca)[0])
                recon_pca += cb_pca[ri]
                residual_pca -= cb_pca[ri]
                tokens.append(vocab[chosen]["start"] + ri)
                rvq_used += 1
                r_seg = recon_pca @ W.T + mn
                mse_seg = np.mean((seg_orig - r_seg) ** 2)
                seg_psnr = 20 * math.log10(32767.0 / max(math.sqrt(mse_seg), 1e-8))
                if seg_psnr >= seg_target_psnr:
                    break
        else:
            recon_pca = seg_pca

        rvq_counts.append(rvq_used)
        seg = recon_pca @ W.T + mn
        al = min(chosen, NP - p)
        recon[p:p + al] = seg[:al]
        p += chosen

    return recon[:N], tokens, rvq_counts, scale_log


def _format_scale_dist(scale_log):
    dist = {}
    for s in scale_log:
        dist[s] = dist.get(s, 0) + 1
    return " ".join(
        f"L{s}:{dist.get(s,0)}({dist.get(s,0)/len(scale_log)*100:.0f}%)"
        for s in sorted_scales
    )


def _format_rvq_hist(rvq_counts):
    hist = {}
    for r in rvq_counts:
        hist[r] = hist.get(r, 0) + 1
    return " ".join(
        f"rvq{k}:{v}({v/len(rvq_counts)*100:.0f}%)"
        for k, v in sorted(hist.items())
    )


print()
for seg_target in SEG_TARGETS:
    for max_rvq in MAX_RVQ_OPTIONS:
        recon, tokens, rvq_c, sc_log = encode_adaptive(audio, THRESHOLD, max_rvq, seg_target)
        mse = np.mean((audio[:len(recon)] - recon) ** 2)
        psnr = 20 * math.log10(32767.0 / max(math.sqrt(mse), 1e-8))
        bps = len(tokens) * bits / N
        tps = len(tokens) / (N / sr)
        avg_rvq = np.mean(rvq_c)
        print(
            f"seg>={seg_target} max={max_rvq}: PSNR={psnr:.2f}  "
            f"tok/s={tps:4.0f}  BPS={bps:.4f}  "
            f"ratio={int(16/max(bps,0.001)):3d}:1  "
            f"avg_rvq={avg_rvq:.1f}  [{_format_scale_dist(sc_log)}]"
        )
        print(f"         rvq: {_format_rvq_hist(rvq_c)}")

        if psnr >= 40 and seg_target == 40 and max_rvq == 6:
            out = os.path.join(WORK_DIR, "listen_bigK_adaptive_rvq.wav")
            sf.write(out, np.clip(recon, -32768, 32767).astype(np.int16), sr)
            print(f"  >>> SAVED {out}")

out_orig = os.path.join(WORK_DIR, "listen_original.wav")
sf.write(out_orig, audio.astype(np.int16), sr)
print(f"\noriginal: {out_orig}")
