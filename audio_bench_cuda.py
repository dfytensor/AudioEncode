"""
audio_bench_cuda.py — 多尺度自适应音频 VQ 编码 GPU 基准测试
============================================================

使用 GPU 加速的 VQ 编解码，测试不同 PSNR 阈值下的编码性能。
支持递归细分 (BFS) 编码策略。

用法:
    python audio_bench_cuda.py

输入:
    audio_codebook_L{200,400,800,1600}_K*.npz  — 多尺度码本
"""

import os
import sys
import time
import math
import re

import numpy as np
import torch
import soundfile as sf

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
ALL_SCALES = [1600, 800, 400, 200]
AUDIO_DIR = r"D:\audios"
TEST_FILE_COUNT = 50
PSNR_THRESHOLDS = [28, 30, 35]
DEVICE = "cuda"

print(f"[GPU] {torch.cuda.get_device_name(0)}")


def load_codebooks(cb_dir):
    codebooks = {}
    for fn in sorted(os.listdir(cb_dir)):
        m = re.match(r"audio_codebook_L(\d+)_K(\d+)\.npz", fn)
        if m:
            seg_len = int(m.group(1))
            d = np.load(os.path.join(cb_dir, fn))
            cb = d["codebook"].astype(np.float32)
            K = int(d["K"])
            cb_t = torch.from_numpy(cb).to(DEVICE)
            cb_sq = (cb_t ** 2).sum(dim=1)
            codebooks[seg_len] = (cb_t, cb_sq, K)
            print(f"  L={seg_len}: K={K}  utilization={100*(cb_sq>0).sum().item()/K:.0f}%")
    return codebooks


def build_vocab(codebooks):
    off = {}
    pos = 0
    for seg_len in ALL_SCALES:
        if seg_len in codebooks:
            K = codebooks[seg_len][2]
            off[seg_len] = {"start": pos, "end": pos + K}
            pos += K
            child = seg_len // 2
            if child >= min(ALL_SCALES) and child in codebooks:
                off[f"sub_{seg_len}"] = pos
                pos += 1
    off["total"] = pos
    return off


def batch_nearest_gpu(segs_np, cb_t, cb_sq):
    if len(segs_np) == 0:
        return np.array([], dtype=np.int32)
    B = torch.from_numpy(segs_np.astype(np.float32)).to(DEVICE)
    B_sq = (B ** 2).sum(dim=1, keepdim=True)
    cross = B @ cb_t.T
    dists = B_sq + cb_sq.unsqueeze(0) - 2 * cross
    return torch.argmin(dists, dim=1).cpu().numpy().astype(np.int32)


def seg_psnr_gpu(segs_t, recon_t):
    diff = segs_t - recon_t
    mse = (diff ** 2).mean(dim=1)
    return torch.where(
        mse < 1e-8,
        torch.tensor(100.0, device=DEVICE),
        20.0 * torch.log10(
            torch.tensor(32767.0, device=DEVICE) / torch.sqrt(torch.clamp(mse, 1e-8))
        ),
    )


def encode_audio_gpu(audio_float, codebooks, psnr_thr):
    actual_max = max(codebooks.keys())
    N = len(audio_float)
    pad = (actual_max - N % actual_max) % actual_max
    if pad:
        audio_float = np.concatenate([audio_float, np.zeros(pad, dtype=np.float32)])
    NP = len(audio_float)
    n_blocks = NP // actual_max
    min_scale = min(codebooks.keys())
    sorted_scales = sorted(codebooks.keys(), reverse=True)

    tree = []
    pending = []
    for i in range(n_blocks):
        nid = len(tree)
        tree.append({"mode": "pending", "seg_len": actual_max, "pos": i * actual_max})
        pending.append((i * actual_max, actual_max, nid))

    for level_len in sorted_scales:
        to_proc = [(pos, sl, nid) for pos, sl, nid in pending if sl == level_len]
        pending = [(pos, sl, nid) for pos, sl, nid in pending if sl != level_len]
        if not to_proc:
            continue
        n = len(to_proc)
        segs = np.zeros((n, level_len), dtype=np.float32)
        for k, (pos, sl, nid) in enumerate(to_proc):
            segs[k] = audio_float[pos:pos + level_len]
        cb_t, cb_sq, K = codebooks[level_len]
        indices = batch_nearest_gpu(segs, cb_t, cb_sq)
        recon_segs = cb_t[torch.from_numpy(indices).to(DEVICE)]
        segs_t = torch.from_numpy(segs).to(DEVICE)
        psnrs = seg_psnr_gpu(segs_t, recon_segs).cpu().numpy()
        for k, (pos, sl, nid) in enumerate(to_proc):
            if psnrs[k] >= psnr_thr:
                tree[nid] = {"mode": "intra", "seg_len": level_len, "pos": pos, "index": int(indices[k])}
            else:
                child_len = level_len // 2
                if child_len >= min_scale and child_len in codebooks:
                    c0 = len(tree)
                    c1 = c0 + 1
                    tree.append({"mode": "pending", "seg_len": child_len, "pos": pos})
                    tree.append({"mode": "pending", "seg_len": child_len, "pos": pos + child_len})
                    tree[nid] = {"mode": "sub", "seg_len": level_len, "pos": pos, "children": [c0, c1]}
                    pending.append((pos, child_len, c0))
                    pending.append((pos + child_len, child_len, c1))
                else:
                    tree[nid] = {"mode": "intra", "seg_len": level_len, "pos": pos, "index": int(indices[k])}

    block_list = []

    def _collect(nid):
        node = tree[nid]
        block_list.append(node)
        if node["mode"] == "sub":
            _collect(node["children"][0])
            _collect(node["children"][1])

    root_ids = [i for i, n in enumerate(tree) if n["seg_len"] == actual_max and i < n_blocks]
    for rid in root_ids:
        _collect(rid)
    return block_list, NP, N, actual_max


def blocks_to_tokens(block_list, vocab):
    tokens = []
    for b in block_list:
        if b["mode"] == "intra":
            o = vocab[b["seg_len"]]
            tokens.append(o["start"] + b["index"])
        elif b["mode"] == "sub":
            tokens.append(vocab[f"sub_{b['seg_len']}"])
    return tokens


def decode_from_tokens(tokens, NP, actual_max, codebooks, vocab):
    recon = np.zeros(NP, dtype=np.float32)
    pos = [0]

    def _decode(seg_len, position):
        t = tokens[pos[0]]
        pos[0] += 1
        sub_key = f"sub_{seg_len}"
        if sub_key in vocab and t == vocab[sub_key]:
            child_len = seg_len // 2
            _decode(child_len, position)
            _decode(child_len, position + child_len)
            return
        if seg_len in vocab and seg_len in codebooks:
            o = vocab[seg_len]
            idx = t - o["start"]
            cb_t = codebooks[seg_len][0]
            actual_len = min(seg_len, NP - position)
            recon[position:position + actual_len] = cb_t[idx].cpu().numpy()[:actual_len]

    for i in range(0, NP, actual_max):
        _decode(actual_max, i)
    return recon


codebooks = load_codebooks(WORK_DIR)
vocab = build_vocab(codebooks)
bits_per_tok = math.ceil(math.log2(max(vocab["total"], 2)))
print(f"[vocab] total={vocab['total']}  {bits_per_tok} bits/token\n")

test_files = []
for dp, _, fns in os.walk(AUDIO_DIR):
    for fn in fns:
        if fn.lower().endswith(".wav"):
            test_files.append(os.path.join(dp, fn))
np.random.seed(42)
np.random.shuffle(test_files)
test_files = test_files[:TEST_FILE_COUNT]
print(f"[test] {len(test_files)} files\n")

for psnr_thr in PSNR_THRESHOLDS:
    print(f"{'='*60}")
    print(f"PSNR threshold = {psnr_thr}dB")
    print(f"{'='*60}")
    results = []
    t_total = time.time()
    for i, path in enumerate(test_files):
        try:
            data, sr = sf.read(path, dtype="int16")
            if data.ndim > 1:
                data = data.mean(axis=1).astype(np.int16)
            audio_float = data.astype(np.float32)
            N = len(audio_float)
            if N < 1600:
                continue
            t0 = time.time()
            block_list, NP, orig_N, actual_max = encode_audio_gpu(audio_float, codebooks, psnr_thr)
            tokens = blocks_to_tokens(block_list, vocab)
            recon = decode_from_tokens(tokens, NP, actual_max, codebooks, vocab)
            recon = recon[:orig_N]
            elapsed = time.time() - t0
            mse = np.mean((audio_float - recon) ** 2)
            psnr_val = 20 * math.log10(32767.0 / max(math.sqrt(mse), 1e-8))
            sig_p = np.mean(audio_float ** 2)
            snr_val = 10 * math.log10(max(sig_p, 1e-8) / max(mse, 1e-8))
            bps = len(tokens) * bits_per_tok / N
            results.append({"psnr": psnr_val, "snr": snr_val, "bps": bps, "time": elapsed})
        except Exception:
            pass
        if (i + 1) % 10 == 0:
            avg_p = np.mean([r["psnr"] for r in results]) if results else 0
            print(f"  {i+1}/{len(test_files)}  avgPSNR={avg_p:.2f}dB")

    if results:
        avg_psnr = np.mean([r["psnr"] for r in results])
        avg_snr = np.mean([r["snr"] for r in results])
        avg_bps = np.mean([r["bps"] for r in results])
        avg_time = np.mean([r["time"] for r in results])
        total_t = time.time() - t_total
        print(f"\n  === Results ({len(results)} files) ===")
        print(f"  Avg PSNR = {avg_psnr:.2f} dB")
        print(f"  Avg SNR  = {avg_snr:.2f} dB")
        print(f"  Avg BPS  = {avg_bps:.4f}  (ratio {16/max(avg_bps,0.001):.0f}:1)")
        print(f"  Avg time = {avg_time:.3f}s/file  total={total_t:.1f}s\n")

print("All benchmarks complete")
