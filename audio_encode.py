#!/usr/bin/env python3
"""
audio_encode.py — 多尺度自适应音频VQ编码与解码
================================================

自适应编码策略 (递归细分):
  L=1600 → L=800 → L=400 → L=200
  PSNR < 阈值的段会被细分到更小的尺度重新编码。

Vocab 布局:
  [0 .. K_1600)          — L=1600 INTRA
  [K_1600]               — SUB_1600 (细分到 800)
  [+K_800]               — L=800 INTRA
  [SUB_800]              — 细分到 400
  [+K_400]               — L=400 INTRA
  [SUB_400]              — 细分到 200
  [+K_200]               — L=200 INTRA

使用方式:
    python audio_encode.py encode input.wav --output encoded.npz
    python audio_encode.py encode input.wav --psnr 35
    python audio_encode.py decode encoded.npz --output decoded.wav
    python audio_encode.py decode encoded.npz --ref input.wav
"""

import os, sys, time, math, re, argparse
import numpy as np
import soundfile as sf
from scipy.signal import medfilt, butter, sosfiltfilt

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
ALL_SCALES = [1600, 800, 600, 500, 400, 300, 200, 100]
MAX_LEN = 1600


_torch_device = None


def _get_device():
    global _torch_device
    if _torch_device is None:
        try:
            import torch
            _torch_device = 'cuda' if torch.cuda.is_available() else None
        except ImportError:
            _torch_device = None
    return _torch_device


# ==================== 码本加载 ====================

def load_codebook(path):
    d = np.load(path)
    cb = d['codebook'].astype(np.float32)
    K = int(d['K'])
    seg_len = int(d['seg_len'])
    return cb, K, seg_len


def find_codebooks(cb_dir=None):
    d = cb_dir or WORK_DIR
    paths = {}
    for fn in os.listdir(d):
        m = re.match(r'audio_codebook_L(\d+)_K(\d+)\.npz', fn)
        if m:
            seg_len = int(m.group(1))
            paths[seg_len] = os.path.join(d, fn)
    return paths


def load_all_codebooks(cb_paths):
    codebooks = {}
    for seg_len, path in sorted(cb_paths.items()):
        cb, K, sl = load_codebook(path)
        assert sl == seg_len, f"{path}: seg_len={sl}, expected {seg_len}"
        codebooks[seg_len] = (cb, K)
        print(f"[码本] L={seg_len}: K={K}, shape={cb.shape}")
    return codebooks


# ==================== VQ 工具 ====================

def batch_nearest(segments, cb):
    if len(segments) == 0:
        return np.array([], dtype=np.int32)
    seg_flat = segments.reshape(len(segments), -1)
    cb_flat = cb.reshape(cb.shape[0], -1)
    dev = _get_device()
    if dev is not None:
        import torch
        B = torch.from_numpy(seg_flat).to(dev)
        C = torch.from_numpy(cb_flat).to(dev)
        dists = torch.cdist(B, C)
        return torch.argmin(dists, dim=1).cpu().numpy().astype(np.int32)
    cb_sq = np.sum(cb_flat ** 2, axis=1)
    indices = np.empty(len(seg_flat), dtype=np.int32)
    bs = 2000
    for i in range(0, len(seg_flat), bs):
        end = min(i + bs, len(seg_flat))
        batch = seg_flat[i:end]
        cross = batch @ cb_flat.T
        dists = np.sum(batch ** 2, axis=1)[:, None] + cb_sq[None, :] - 2 * cross
        indices[i:end] = np.argmin(dists, axis=1)
    return indices


def segment_psnr(orig, recon):
    diff = orig.astype(np.float32) - recon.astype(np.float32)
    mse = np.mean(diff ** 2, axis=tuple(range(1, diff.ndim)))
    return np.where(mse < 1e-8, 100.0,
                    20.0 * np.log10(32767.0 / np.sqrt(np.maximum(mse, 1e-8))))


def compute_psnr(orig, recon):
    mse = np.mean((orig.astype(np.float32) - recon.astype(np.float32)) ** 2)
    if mse < 1e-8:
        return 100.0
    return 20.0 * math.log10(32767.0 / math.sqrt(mse))


def compute_snr(orig, recon):
    signal_power = np.mean(orig.astype(np.float32) ** 2)
    noise_power = np.mean((orig.astype(np.float32) - recon.astype(np.float32)) ** 2)
    if noise_power < 1e-8:
        return 100.0
    return 10.0 * math.log10(max(signal_power, 1e-8) / noise_power)


# ==================== Vocab ====================

def build_vocab(codebooks):
    off = {}
    pos = 0
    for seg_len in ALL_SCALES:
        if seg_len in codebooks:
            K = codebooks[seg_len][1]
            off[seg_len] = {'start': pos, 'end': pos + K}
            pos += K
            child_len = seg_len // 2
            if child_len >= min(ALL_SCALES) and child_len in codebooks:
                off[f'sub_{seg_len}'] = pos
                pos += 1
    off['total'] = pos
    return off


def compute_bps(tokens, N, vocab):
    bits_per_tok = math.ceil(math.log2(max(vocab['total'], 2)))
    total_bits = len(tokens) * bits_per_tok
    return total_bits / max(N, 1), total_bits


# ==================== BFS 分层编码 ====================

def _find_child_scale(seg_len, codebooks):
    for s in sorted(codebooks.keys()):
        if s < seg_len and seg_len % s == 0:
            return s
    return None


def encode_audio_greedy(audio_float, codebooks, psnr_thr, rvq_levels=0):
    """贪心变长编码: 预计算每尺度所有位置PSNR, 贪心选最大满足尺度的段."""
    sorted_scales = sorted(codebooks.keys(), reverse=True)
    min_scale = min(codebooks.keys())
    N = len(audio_float)
    pad = (min_scale - N % min_scale) % min_scale
    if pad:
        audio_float = np.concatenate([audio_float, np.zeros(pad, dtype=np.float32)])
    NP = len(audio_float)

    scale_psnr = {}
    scale_idx = {}
    for scale in sorted_scales:
        cb, K = codebooks[scale]
        n_pos = NP - scale + 1
        if n_pos <= 0:
            continue
        positions = list(range(0, n_pos, min_scale))
        segs = np.zeros((len(positions), scale), dtype=np.float32)
        for i, p in enumerate(positions):
            segs[i] = audio_float[p:p + scale]
        indices = batch_nearest(segs, cb)
        recon_segs = cb[indices]
        psnrs = segment_psnr(segs, recon_segs)
        psnr_map = {}
        idx_map = {}
        for i, p in enumerate(positions):
            psnr_map[p] = float(psnrs[i])
            idx_map[p] = int(indices[i])
        scale_psnr[scale] = psnr_map
        scale_idx[scale] = idx_map

    segments = []
    pos = 0
    while pos < NP:
        chosen_scale = None
        for scale in sorted_scales:
            if scale not in scale_psnr:
                continue
            if pos + scale > NP:
                continue
            if pos in scale_psnr[scale] and scale_psnr[scale][pos] >= psnr_thr:
                chosen_scale = scale
                break
        if chosen_scale is None:
            chosen_scale = min_scale
            if pos not in scale_idx.get(chosen_scale, {}):
                seg = audio_float[pos:pos + chosen_scale]
                cb, K = codebooks[chosen_scale]
                idx = int(batch_nearest(seg.reshape(1, -1), cb)[0])
            else:
                idx = scale_idx[chosen_scale][pos]

        if chosen_scale in scale_idx and pos in scale_idx[chosen_scale]:
            chosen_idx = scale_idx[chosen_scale][pos]
        else:
            seg = audio_float[pos:pos + chosen_scale]
            cb, K = codebooks[chosen_scale]
            chosen_idx = int(batch_nearest(seg.reshape(1, -1), cb)[0])

        rvq_indices = []
        if rvq_levels > 0:
            cb, K = codebooks[chosen_scale]
            seg = audio_float[pos:pos + chosen_scale]
            recon = cb[chosen_idx].copy()
            residual = seg - recon
            for _ in range(rvq_levels):
                ri = int(batch_nearest(residual.reshape(1, -1), cb)[0])
                rvq_cw = cb[ri]
                recon += rvq_cw
                residual -= rvq_cw
                rvq_indices.append(ri)

        segments.append({
            'mode': 'intra',
            'seg_len': chosen_scale,
            'pos': pos,
            'index': chosen_idx,
            'rvq_indices': rvq_indices,
        })
        pos += chosen_scale

    return segments, NP, N, max(codebooks.keys())


def decode_greedy(tokens, NP, codebooks, vocab, rvq_levels=0):
    """贪心解码: 顺序读取 token, 根据 token 值判断尺度."""
    recon = np.zeros(NP, dtype=np.float32)
    pos_tok = 0
    pos_audio = 0

    scale_ranges = []
    for s in sorted(codebooks.keys()):
        if s in vocab:
            scale_ranges.append((s, vocab[s]['start'], vocab[s]['end']))

    while pos_tok < len(tokens) and pos_audio < NP:
        t = tokens[pos_tok]
        pos_tok += 1

        seg_len = None
        for s, start, end in scale_ranges:
            if start <= t < end:
                seg_len = s
                idx = t - start
                break

        if seg_len is None:
            continue

        cb = codebooks[seg_len][0]
        seg = cb[idx].copy()
        for _ in range(rvq_levels):
            t2 = tokens[pos_tok]
            pos_tok += 1
            idx2 = t2 - vocab[seg_len]['start']
            seg += cb[idx2]

        actual_len = min(seg_len, NP - pos_audio)
        recon[pos_audio:pos_audio + actual_len] = seg[:actual_len]
        pos_audio += seg_len

    return recon


def encode_audio(audio_float, codebooks, psnr_thr, rvq_levels=0):
    actual_max = max(codebooks.keys())
    N = len(audio_float)
    pad = (actual_max - N % actual_max) % actual_max
    if pad:
        audio_float = np.concatenate([audio_float, np.zeros(pad, dtype=np.float32)])
    NP = len(audio_float)
    n_blocks = NP // actual_max

    sorted_scales = sorted([s for s in codebooks.keys()], reverse=True)

    tree = []
    pending = []
    for i in range(n_blocks):
        nid = len(tree)
        tree.append({'mode': 'pending', 'seg_len': actual_max,
                     'pos': i * actual_max})
        pending.append((i * actual_max, actual_max, nid))

    stats = {'intra': 0, 'sub': 0}
    size_count = {}

    for level_len in sorted_scales:
        to_proc = [(pos, sl, nid) for pos, sl, nid in pending
                   if sl == level_len]
        pending = [(pos, sl, nid) for pos, sl, nid in pending
                   if sl != level_len]
        if not to_proc:
            continue

        n = len(to_proc)
        segs = np.zeros((n, level_len), dtype=np.float32)
        for k, (pos, sl, nid) in enumerate(to_proc):
            segs[k] = audio_float[pos:pos + level_len]

        cb, K = codebooks[level_len]
        indices = batch_nearest(segs, cb)
        recon_segs = cb[indices]
        psnrs = segment_psnr(segs, recon_segs)

        intra_mask = psnrs >= psnr_thr
        child_len = _find_child_scale(level_len, codebooks)
        can_sub = child_len is not None
        if can_sub:
            final_intra = intra_mask
        else:
            final_intra = np.ones(n, dtype=bool)

        if rvq_levels > 0 and np.any(final_intra):
            intra_idx = np.where(final_intra)[0]
            intra_recon = recon_segs[intra_idx].copy()
            residuals = segs[intra_idx] - intra_recon
            rvq_all = np.zeros((len(intra_idx), rvq_levels), dtype=np.int32)
            for lv in range(rvq_levels):
                ri = batch_nearest(residuals, cb)
                rvq_all[:, lv] = ri
                rvq_cws = cb[ri]
                intra_recon += rvq_cws
                residuals = residuals - rvq_cws

        for k, (pos, sl, nid) in enumerate(to_proc):
            key = f'L{level_len}'
            if final_intra[k]:
                rvq_idx = []
                if rvq_levels > 0:
                    ii = int(np.where(intra_idx == k)[0][0])
                    rvq_idx = rvq_all[ii].tolist()
                tree[nid] = {'mode': 'intra', 'seg_len': level_len,
                             'pos': pos, 'index': int(indices[k]),
                             'rvq_indices': rvq_idx}
                stats['intra'] += 1
                size_count[key] = size_count.get(key, 0) + 1
            else:
                n_ch = level_len // child_len
                children = []
                for c in range(n_ch):
                    cid = len(tree)
                    tree.append({'mode': 'pending', 'seg_len': child_len,
                                 'pos': pos + c * child_len})
                    children.append(cid)
                    pending.append((pos + c * child_len, child_len, cid))
                tree[nid] = {'mode': 'sub', 'seg_len': level_len,
                             'pos': pos, 'children': children}
                stats['sub'] += 1
                sk = f'L{level_len}_sub'
                size_count[sk] = size_count.get(sk, 0) + 1

    block_list = []

    def _collect(nid):
        node = tree[nid]
        block_list.append(node)
        if node['mode'] == 'sub':
            for cid in node['children']:
                _collect(cid)

    root_ids = [i for i, n in enumerate(tree)
                if n['seg_len'] == actual_max]
    for rid in root_ids:
        _collect(rid)

    return block_list, NP, N, actual_max, stats, size_count


# ==================== Token 序列化 ====================

def blocks_to_tokens(block_list, vocab):
    tokens = []
    for b in block_list:
        if b['mode'] == 'intra':
            o = vocab[b['seg_len']]
            tokens.append(o['start'] + b['index'])
            for ri in b.get('rvq_indices', []):
                tokens.append(o['start'] + ri)
        elif b['mode'] == 'sub':
            tokens.append(vocab[f'sub_{b["seg_len"]}'])
    return tokens


# ==================== 递归解码 ====================

def decode_from_tokens(tokens, NP, actual_max, codebooks, vocab,
                       rvq_levels=0):
    recon = np.zeros(NP, dtype=np.float32)
    pos = 0

    sorted_scales = sorted(codebooks.keys(), reverse=True)

    def _decode(seg_len, position):
        nonlocal pos
        t = tokens[pos]; pos += 1

        sub_key = f'sub_{seg_len}'
        if sub_key in vocab and t == vocab[sub_key]:
            child_len = _find_child_scale(seg_len, codebooks)
            n_ch = seg_len // child_len
            for c in range(n_ch):
                _decode(child_len, position + c * child_len)
            return

        if seg_len in vocab and seg_len in codebooks:
            o = vocab[seg_len]
            idx = t - o['start']
            cb = codebooks[seg_len][0]
            seg = cb[idx].copy()
            for _ in range(rvq_levels):
                t2 = tokens[pos]; pos += 1
                idx2 = t2 - o['start']
                seg = seg + cb[idx2]
            actual_len = min(seg_len, NP - position)
            recon[position:position + actual_len] = seg[:actual_len]

    for i in range(0, NP, actual_max):
        _decode(actual_max, i)

    return recon


# ==================== 音频平滑后处理 ====================

def _get_boundary_positions(N, seg_lens=None):
    if seg_lens is None:
        seg_lens = [200, 400, 800, 1600]
    positions = set()
    for sl in seg_lens:
        for p in range(sl, N, sl):
            positions.add(p)
    return sorted(positions)


def smooth_boundary(recon, strength=0.6, radius=16):
    """
    段边界感知去块效应 — 音频版 deblock
    在 VQ 段边界处做加权平均，消除咔嗒声/爆音。
    strength: 0~1 越大平滑越强
    radius: 边界两侧平滑采样数
    """
    out = recon.copy()
    N = len(out)
    positions = _get_boundary_positions(N)
    kernel = np.array([0.05, 0.15, 0.6, 0.15, 0.05], dtype=np.float32)

    for pos in positions:
        start = max(0, pos - radius)
        end = min(N, pos + radius)
        window_len = end - start
        if window_len < 5:
            continue
        pad_left = pos - start
        pad_right = end - pos
        half_k = len(kernel) // 2
        smoothed = np.zeros(window_len, dtype=np.float32)
        for i in range(window_len):
            w_sum = 0.0
            val = 0.0
            for j in range(len(kernel)):
                idx = i - half_k + j
                if 0 <= idx < window_len:
                    val += out[start + idx] * kernel[j]
                    w_sum += kernel[j]
            smoothed[i] = val / w_sum

        dist = np.abs(np.arange(window_len) - pad_left)
        blend = np.maximum(0, 1.0 - dist / (radius + 1)) * strength
        out[start:end] = out[start:end] * (1 - blend) + smoothed * blend

    return out


def smooth_lowpass(recon, sr, cutoff_ratio=0.85, order=4):
    """
    低通滤波 — 去除量化高频噪声 (音频版 gaussian)
    cutoff_ratio: 截止频率占 Nyquist 的比例
    """
    nyq = sr / 2.0
    cutoff = nyq * cutoff_ratio
    sos = butter(order, cutoff / nyq, btype='low', output='sos')
    return sosfiltfilt(sos, recon).astype(np.float32)


def smooth_median(recon, kernel_size=5):
    """中值滤波 — 去除脉冲/咔嗒噪声"""
    return medfilt(recon, kernel_size=kernel_size).astype(np.float32)


def smooth_guided(recon, radius=32, eps=0.01):
    """
    导向滤波 1D 版 — 音频版 guided filter
    使用自身作为引导信号，保留包络同时平滑量化噪声。
    """
    from scipy.ndimage import uniform_filter1d

    def _box1d(x, r):
        return uniform_filter1d(x, 2 * r + 1, mode='reflect')

    def _guided1d(p, I, r, eps):
        mean_I = _box1d(I, r)
        mean_p = _box1d(p, r)
        corr_Ip = _box1d(I * p, r)
        var_I = _box1d(I * I, r) - mean_I * mean_I
        a = (corr_Ip - mean_I * mean_p) / (var_I + eps)
        b = mean_p - a * mean_I
        mean_a = _box1d(a, r)
        mean_b = _box1d(b, r)
        return mean_a * I + mean_b

    return _guided1d(recon, recon, radius, eps).astype(np.float32)


def smooth_wiener(recon, noise_power=None, block_size=512):
    """
    Wiener 滤波 — 频域降噪
    估计噪声功率谱后做频域 Wiener 滤波，有效去除量化噪声。
    """
    N = len(recon)
    window = np.hanning(block_size)
    hop = block_size // 2

    if noise_power is None:
        stft = np.fft.rfft(recon[:block_size] * window)
        noise_power = np.mean(np.abs(stft) ** 2) * 0.1

    out = np.zeros(N, dtype=np.float32)
    window_sum = np.zeros(N, dtype=np.float32)

    for start in range(0, N - block_size + 1, hop):
        block = recon[start:start + block_size] * window
        spectrum = np.fft.rfft(block)
        power = np.abs(spectrum) ** 2
        gain = np.maximum(power - noise_power, 0) / np.maximum(power, 1e-8)
        filtered = np.fft.irfft(spectrum * gain, n=block_size)
        out[start:start + block_size] += filtered * window
        window_sum[start:start + block_size] += window ** 2

    nonzero = window_sum > 1e-8
    out[nonzero] /= window_sum[nonzero]
    out[:block_size // 2] = recon[:block_size // 2]
    out[-(block_size // 2):] = recon[-(block_size // 2):]
    return out


def smooth_overlap_add(recon, codebooks, vocab, tokens, NP, actual_max):
    """
    Overlap-Add 解码 — 段边界交叉淡入淡出
    解码时相邻段有 overlap，用 Hann 窗加权合成，彻底消除边界不连续。
    """
    overlap = 32
    sorted_scales = sorted(codebooks.keys(), reverse=True)

    def _decode_block(seg_len, position, buf):
        nonlocal tokens, pos
        t = tokens[pos]; pos += 1
        sub_key = f'sub_{seg_len}'
        if sub_key in vocab and t == vocab[sub_key]:
            child_len = seg_len // 2
            _decode_block(child_len, position, buf)
            _decode_block(child_len, position + child_len, buf)
            return
        if seg_len in vocab and seg_len in codebooks:
            o = vocab[seg_len]
            idx = t - o['start']
            cb = codebooks[seg_len][0]
            seg = cb[idx][:seg_len]
            actual_len = min(seg_len, NP - position)
            seg_part = seg[:actual_len]
            win_len = len(seg_part)
            window = np.ones(win_len, dtype=np.float32)
            if position > 0 and overlap > 0:
                ramp = min(overlap, win_len // 2)
                window[:ramp] = np.linspace(0, 1, ramp)
            if position + win_len < NP and overlap > 0:
                ramp = min(overlap, win_len // 2)
                window[-ramp:] = np.linspace(1, 0, ramp)
            buf[position:position + actual_len] += seg_part * window
            win_buf[position:position + actual_len] += window

    pos = 0
    buf = np.zeros(NP, dtype=np.float32)
    win_buf = np.zeros(NP, dtype=np.float32)

    for i in range(0, NP, actual_max):
        _decode_block(actual_max, i, buf)

    nonzero = win_buf > 1e-8
    buf[nonzero] /= win_buf[nonzero]
    return buf


def smooth_audio(recon, method='boundary', sr=48000, **kwargs):
    """
    音频解码后平滑，类比 encode.py 的 smooth_image。
    method 可选:
      boundary    — 段边界去块效应 (默认)
      lowpass     — 低通滤波去量化噪声
      median      — 中值滤波去脉冲噪声
      guided      — 导向滤波 (保包络去噪声)
      wiener      — Wiener 频域降噪
      overlap_add — Overlap-Add 重解码 (需额外参数)
      combo       — boundary + lowpass
      combo2      — boundary + guided
      combo3      — wiener + boundary
    """
    if method == 'none' or method is None:
        return recon

    t0 = time.time()
    if method == 'boundary':
        strength = kwargs.get('strength', 0.6)
        result = smooth_boundary(recon, strength=strength)
        print(f"    [平滑] boundary  strength={strength}", end='')
    elif method == 'lowpass':
        ratio = kwargs.get('cutoff_ratio', 0.85)
        result = smooth_lowpass(recon, sr, cutoff_ratio=ratio)
        print(f"    [平滑] lowpass  cutoff_ratio={ratio}", end='')
    elif method == 'median':
        ks = kwargs.get('kernel_size', 5)
        result = smooth_median(recon, kernel_size=ks)
        print(f"    [平滑] median  kernel_size={ks}", end='')
    elif method == 'guided':
        radius = kwargs.get('radius', 32)
        eps = kwargs.get('eps', 0.01)
        result = smooth_guided(recon, radius=radius, eps=eps)
        print(f"    [平滑] guided  radius={radius} eps={eps}", end='')
    elif method == 'wiener':
        result = smooth_wiener(recon)
        print(f"    [平滑] wiener", end='')
    elif method == 'combo':
        strength = kwargs.get('strength', 0.5)
        result = smooth_boundary(recon, strength=strength)
        result = smooth_lowpass(result, sr, cutoff_ratio=0.9)
        print(f"    [平滑] combo (boundary+lowpass)", end='')
    elif method == 'combo2':
        result = smooth_boundary(recon, strength=0.4)
        result = smooth_guided(result, radius=32, eps=0.02)
        print(f"    [平滑] combo2 (boundary+guided)", end='')
    elif method == 'combo3':
        result = smooth_wiener(recon)
        result = smooth_boundary(result, strength=0.4)
        print(f"    [平滑] combo3 (wiener+boundary)", end='')
    else:
        print(f"    [平滑] 未知方法 '{method}'，跳过")
        return recon

    elapsed = time.time() - t0
    print(f"  耗时={elapsed:.3f}s")
    return result


# ==================== 主入口 ====================

def main():
    parser = argparse.ArgumentParser(description='多尺度自适应音频VQ编解码')
    sub = parser.add_subparsers(dest='cmd')

    ep = sub.add_parser('encode', help='编码音频')
    ep.add_argument('input', help='输入WAV文件')
    ep.add_argument('--output', default=None, help='输出路径')
    ep.add_argument('--cb-dir', default=WORK_DIR)
    ep.add_argument('--psnr', type=float, default=35, help='PSNR阈值(dB)')

    dp = sub.add_parser('decode', help='解码音频')
    dp.add_argument('input', help='编码文件 .npz')
    dp.add_argument('--output', default=None, help='输出WAV路径')
    dp.add_argument('--cb-dir', default=WORK_DIR)
    dp.add_argument('--ref', default=None, help='原始WAV (计算质量)')
    dp.add_argument('--smooth', type=str, default='none',
                    choices=['none', 'boundary', 'lowpass', 'median',
                             'guided', 'wiener', 'combo', 'combo2', 'combo3'],
                    help='解码后平滑方法 (默认: none)')

    args = parser.parse_args()
    if args.cmd is None:
        parser.print_help()
        return

    cb_paths = find_codebooks(args.cb_dir)
    if not cb_paths:
        print(f"[错误] 未在 {args.cb_dir} 找到音频码本 "
              f"(audio_codebook_L*_K*.npz)")
        return
    codebooks = load_all_codebooks(cb_paths)
    vocab = build_vocab(codebooks)

    bits_per_tok = math.ceil(math.log2(max(vocab['total'], 2)))
    print(f"[词汇表] total={vocab['total']}  "
          f"({bits_per_tok} bits/token)")
    for seg_len in ALL_SCALES:
        if seg_len in vocab:
            o = vocab[seg_len]
            print(f"  L={seg_len}: [{o['start']}, {o['end']})")
        sub_key = f'sub_{seg_len}'
        if sub_key in vocab:
            print(f"  SUB_{seg_len}: {vocab[sub_key]}")

    if args.cmd == 'encode':
        data, sr = sf.read(args.input, dtype='int16')
        if data.ndim > 1:
            data = data.mean(axis=1).astype(np.int16)
        audio_float = data.astype(np.float32)
        N = len(audio_float)

        print(f"\n{'='*60}")
        print(f"[编码] {os.path.basename(args.input)}")
        print(f"  采样率={sr}Hz  长度={N} ({N/sr:.2f}s)")
        print(f"  PSNR阈值={args.psnr}dB")
        print(f"{'='*60}")

        t0 = time.time()
        block_list, NP, orig_N, actual_max, stats, sc = encode_audio(
            audio_float, codebooks, args.psnr)
        tokens = blocks_to_tokens(block_list, vocab)

        recon = decode_from_tokens(tokens, NP, actual_max, codebooks, vocab)
        recon = recon[:orig_N]
        elapsed = time.time() - t0

        psnr = compute_psnr(audio_float, recon)
        snr = compute_snr(audio_float, recon)
        bps, total_bits = compute_bps(tokens, orig_N, vocab)
        compression = 16.0 / max(bps, 1e-8)

        print(f"\n  结果: PSNR={psnr:.2f}dB  SNR={snr:.2f}dB")
        print(f"  BPS={bps:.4f}  压缩比={compression:.1f}:1")
        print(f"  tokens={len(tokens)}  vocab={vocab['total']}")
        print(f"  块: INTRA={stats['intra']}  SUB={stats['sub']}")
        print(f"  尺寸: {dict(sorted(sc.items()))}")
        print(f"  耗时={elapsed:.2f}s")

        out = args.output or os.path.splitext(args.input)[0] \
            + '.audio_tokens.npz'
        K_values = np.array([codebooks[sl][1]
                             for sl in ALL_SCALES if sl in codebooks],
                            dtype=np.int32)
        np.savez_compressed(out,
                            tokens=np.array(tokens, dtype=np.int32),
                            N=orig_N, NP=NP, sr=sr,
                            actual_max=actual_max,
                            K_values=K_values,
                            psnr_thr=args.psnr,
                            vocab_size=vocab['total'])
        size_kb = os.path.getsize(out) / 1024
        raw_kb = orig_N * 2 / 1024
        print(f"  保存: {out} ({size_kb:.1f}KB, 原始{raw_kb:.1f}KB)")
        print(f"{'='*60}")

    elif args.cmd == 'decode':
        d = np.load(args.input)
        tokens = d['tokens'].tolist()
        N = int(d['N'])
        NP = int(d['NP'])
        sr = int(d['sr'])
        actual_max = int(d.get('actual_max', MAX_LEN))

        print(f"\n{'='*60}")
        print(f"[解码] {os.path.basename(args.input)}")
        print(f"  长度={N}  采样率={sr}Hz  tokens={len(tokens)}")
        print(f"{'='*60}")

        t0 = time.time()
        recon = decode_from_tokens(tokens, NP, actual_max, codebooks, vocab)
        recon = recon[:N]
        elapsed = time.time() - t0

        recon_int16 = np.clip(np.round(recon), -32768, 32767).astype(np.int16)

        if args.smooth != 'none':
            sm = args.smooth
            recon_smoothed = smooth_audio(recon, method=sm, sr=sr)
            recon_smoothed_int16 = np.clip(np.round(recon_smoothed),
                                           -32768, 32767).astype(np.int16)
            if args.ref and os.path.exists(args.ref):
                ref_data, _ = sf.read(args.ref, dtype='int16')
                if ref_data.ndim > 1:
                    ref_data = ref_data.mean(axis=1).astype(np.int16)
                ref_float = ref_data[:N].astype(np.float32)
                psnr_s = compute_psnr(ref_float, recon_smoothed[:N])
                psnr_r = compute_psnr(ref_float, recon[:N])
                print(f"    平滑: PSNR {psnr_r:.2f} → {psnr_s:.2f}dB")
            recon_int16 = recon_smoothed_int16

        out = args.output or os.path.splitext(args.input)[0] + '_decoded.wav'
        sf.write(out, recon_int16, sr)
        print(f"  耗时={elapsed:.2f}s")
        print(f"  保存: {out}")

        if args.ref and os.path.exists(args.ref):
            ref_data, _ = sf.read(args.ref, dtype='int16')
            if ref_data.ndim > 1:
                ref_data = ref_data.mean(axis=1).astype(np.int16)
            ref_float = ref_data[:N].astype(np.float32)
            psnr = compute_psnr(ref_float, recon[:N])
            snr = compute_snr(ref_float, recon[:N])
            print(f"  参考PSNR={psnr:.2f}dB  SNR={snr:.2f}dB")
        print(f"{'='*60}")


if __name__ == '__main__':
    main()
