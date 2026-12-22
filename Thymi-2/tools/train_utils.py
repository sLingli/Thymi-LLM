import os
import json
import math
import torch
from torch.utils.data import Sampler

class Tee:

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()

class ResumableRandomSampler(Sampler):

    def __init__(self, data_len: int, seed: int, start_index: int = 0):
        self.data_len = data_len
        self.seed = seed
        self.start_index = min(max(0, start_index), data_len)

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed)
        perm = torch.randperm(self.data_len, generator=g).tolist()
        return iter(perm[self.start_index:])

    def __len__(self):
        return max(0, self.data_len - self.start_index)

def atomic_save(obj, path: str) -> None:

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)

def fmt_duration(seconds: float) -> str:
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}h{m:02d}m{sec:02d}s"

def detect_gpu_peak_tflops(gpu_name: str) -> float:
    name = (gpu_name or "").upper()
    table = [
        ("B200", 2250.0), ("H200", 989.0), ("H100", 989.0),
        ("A100", 312.0), ("4090", 330.0), ("L40", 181.0),
        ("3090", 142.0), ("L4", 121.0), ("T4", 65.0), ("3050", 25.0),
    ]
    for key, tflops in table:
        if key in name:
            return tflops
    return 0.0

def setup_cuda_perf() -> None:
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """剥掉 torch.compile 外壳，确保存盘权重永远不带 '_orig_mod.' 前缀"""
    return getattr(model, "_orig_mod", model)

def load_bytes_per_token(bin_path: str) -> float:
    meta_path = bin_path + ".meta.json"
    if not os.path.exists(meta_path):
        return 0.0
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return float(meta.get("bytes_per_token", 0.0))

def compute_bpb(loss: float, bytes_per_token: float) -> float:
    if bytes_per_token <= 0.0:
        return 0.0
    return loss / (math.log(2.0) * bytes_per_token)