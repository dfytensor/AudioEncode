# Unicode Audio Codec

多尺度分层自适应音频 VQ 编解码器，基于 PCA 降维 + KMeans 聚类 + 残差向量量化 (RVQ)。

## 架构

```
输入音频 (int16 PCM)
    │
    ├─ L=800 自适应选择 ─── PSNR≥35dB? ──→ 使用 800 码本
    │                                      │
    │                                      └─ PSNR<35dB → 使用 200 码本
    │
    ├─ PCA 降维 (800→128, 200→48)
    │
    ├─ VQ 量化 (K=65536, 16-bit codebook index)
    │
    └─ 自适应 RVQ (最多 5 层, 逐段 PSNR≥40dB 时停止)
```

**核心参数:**

| 参数 | 值 |
|------|------|
| 码本大小 K | 65536 (16-bit) |
| 分层尺度 | 800 + 200 |
| PCA 维度 | L800→128, L200→48 |
| RVQ 最大层数 | 5 |
| 段选择阈值 | 35 dB |
| 段 RVQ 目标 | 40 dB |
| Vocab 大小 | 131072 (17-bit) |

## 性能 (泛化测试, 3×200 条随机采样)

| 指标 | 值 |
|------|------|
| 平均 PSNR | ~35.6 dB |
| 平均 SI-SDR | ~7.3 dB |
| 压缩比 | 62–66:1 |
| BPS | ~0.25 |
| 平均 RVQ 层数 | 3.7–3.8 |
| 泛化稳定性 | 三个 seed 间 PSNR 差异 <0.7 dB |

## 文件结构

```
unicode1/
├── README.md                          # 本文件
├── audio_encode.py                    # 核心编码库 (VQ/PSNR/平滑/编解码)
├── train_k65k_v2.py                   # K=65536 码本训练 (GPU)
├── bench_full_generalize.py           # 泛化能力测试
├── decode_bigK_adaptive.py            # 编解码参数扫描 + 试听导出
├── audio_train_cuda.py                # 通用 VQ 码本训练工具 (GPU)
├── audio_bench_cuda.py                # 通用 VQ 基准测试 (GPU)
├── read_wav.py                        # WAV 文件查看工具
├── bigK_pca_L200_P48_K65536.npz       # L=200 PCA+VQ 码本 (11.5 MB)
├── bigK_pca_L800_P128_K65536.npz      # L=800 PCA+VQ 码本 (30.7 MB)
└── 12.wav                             # 测试音频样本
```

## 码本文件格式 (.npz)

```python
{
    "codebook": np.ndarray,  # shape=(65536, pca_dim), dtype=float32
    "W":        np.ndarray,  # PCA 投影矩阵, shape=(seg_len, pca_dim)
    "mean":     np.ndarray,  # PCA 均值, shape=(seg_len,)
    "seg_len":  int,         # 段长度 (200 或 800)
}
```

## 快速开始

### 环境依赖

```
numpy
soundfile
torch (CUDA, 用于 GPU 加速训练/编码)
scipy (用于音频后处理平滑)
```

### 编解码试听

```bash
python decode_bigK_adaptive.py
# 输出: listen_bigK_adaptive_rvq.wav, listen_original.wav
```

### 泛化测试

```bash
python bench_full_generalize.py
# 需要音频数据集路径 D:\audios
```

### 训练新码本

```bash
# K=65536 多尺度训练
python train_k65k_v2.py

# 通用 K=16384 训练
python audio_train_cuda.py
```

## 编码流程

1. **自适应尺度选择**: 对每个位置计算 L=800 和 L=200 的 VQ PSNR，优先选择满足阈值 (35dB) 的最大尺度
2. **PCA 降维**: 将原始段投影到低维空间 (L800→128d, L200→48d)
3. **VQ 量化**: 在 PCA 空间中做最近邻查找 (K=65536)
4. **残差向量量化**: 在 PCA 空间中迭代量化残差，直到段 PSNR≥40dB 或达到最大层数 (5)
5. **Token 输出**: 每层 RVQ 输出一个 17-bit token (vocab=131072)
