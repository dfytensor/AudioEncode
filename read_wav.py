"""
read_wav.py — WAV 音频读取工具
===============================

快速查看 WAV 文件基本信息。

用法:
    python read_wav.py [path]
    python read_wav.py              # 默认读取 12.wav
"""

import sys
import os
import soundfile as sf
import numpy as np

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WAV = os.path.join(WORK_DIR, "12.wav")


def read_wav_info(path):
    data, sr = sf.read(path, dtype="int16")
    channels = 1 if data.ndim == 1 else data.shape[1]
    duration = len(data) / sr
    peak = np.max(np.abs(data.astype(np.float32)))

    print(f"File:     {os.path.basename(path)}")
    print(f"SampleRate: {sr} Hz")
    print(f"Channels: {channels}")
    print(f"Samples:  {len(data)}")
    print(f"Duration: {duration:.3f} s")
    print(f"Peak:     {peak:.0f} / 32767")
    print(f"Dtype:    int16")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_WAV
    read_wav_info(path)
