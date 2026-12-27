import os
import json
import math
import time
import torch
from torch.utils.data import Sampler

class Tee:

    def __init__(self, *streams):
        self.streams = list(streams)

    def write(self, data):
        for i, s in enumerate(self.streams):
            if s is None:
                continue
            try:
                s.write(data)
            except (OSError, ValueError):
                if i == 0:
                    raise
        return len(data)

    def flush(self):
        for i, s in enumerate(self.streams):
            if s is None:
                continue
            try:
                s.flush()
            except (OSError, ValueError):
                if i == 0:
                    raise

    def __getattr__(self, name):
        if self.streams:
            return getattr(self.streams[0], name)
        raise AttributeError(name)


def sync_log_file(handle, path: str):
    """flush + fsync + close + 以追加模式重开，主动触发 Google Drive FUSE 同步最新日志"""
    if handle is not None:
        try:
            handle.flush()
            os.fsync(handle.fileno())
        except (OSError, ValueError):
            pass
        try:
            handle.close()
        except OSError:
            pass
    try:
        return open(path, "a", encoding="utf-8", buffering=1)
    except OSError:
        return None

class ResumableRandomSampler(Sampler):

    def __init__(self, data_len: int, seed: int, start_index: int = 0):
        self.data_len = data_len
        self.seed = seed
        self.start_index = min(max(0, start_index), data_len)

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed)
        dtype = torch.int32 if self.data_len <= 0x7FFFFFFF else torch.int64
        perm = torch.randperm(self.data_len, generator=g, dtype=dtype)[self.start_index:]
        chunk_size = 65536
        n = perm.numel()
        for start in range(0, n, chunk_size):
            yield from perm[start : start + chunk_size].tolist()

    def __len__(self):
        return max(0, self.data_len - self.start_index)


class ResumableLengthBucketSampler(Sampler):
    """
    零额外开销的可续训长度分桶采样器（Mega-Batch 按长短成桌 + 全局打乱微批顺序）：
    - 先全局随机洗牌，再按 mega_size（默认 64 个微批）分桶按字节长度排序切出微批，
      最后将所有完整微批跨全集再次全局打乱，兼顾极低 Padding（<5%）与无偏梯度分布。
    - 给定相同 (lengths, batch_size, seed)，整轮序列 100% 确定性，支持按 start_index 精确断点续训。
    """

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        seed: int,
        start_index: int = 0,
        mega_mult: int = 64,
    ):
        self.lengths = lengths
        self.data_len = len(lengths)
        self.batch_size = max(1, int(batch_size))
        self.seed = seed
        self.start_index = min(max(0, start_index), self.data_len)
        self.mega_mult = max(1, int(mega_mult))

    def _build_order(self) -> list[int]:
        n = self.data_len
        if n == 0:
            return []
        g = torch.Generator()
        g.manual_seed(self.seed)
        perm = torch.randperm(n, generator=g).tolist()

        bs = self.batch_size
        n_full = (n // bs) * bs
        body = perm[:n_full]
        tail = perm[n_full:]

        mega_size = bs * self.mega_mult
        batches: list[list[int]] = []
        for s in range(0, len(body), mega_size):
            chunk = body[s : s + mega_size]
            chunk.sort(key=self.lengths.__getitem__)
            for b in range(0, len(chunk), bs):
                batches.append(chunk[b : b + bs])

        if len(batches) > 1:
            b_perm = torch.randperm(len(batches), generator=g).tolist()
            batches = [batches[i] for i in b_perm]

        order: list[int] = []
        for batch in batches:
            order.extend(batch)
        order.extend(tail)
        return order

    def __iter__(self):
        order = self._build_order()
        yield from order[self.start_index :]

    def __len__(self):
        return max(0, self.data_len - self.start_index)

def atomic_save(obj, path: str, backup: bool = False, retries: int = 3) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    bak = path + ".bak"
    max_attempts = max(1, int(retries))

    for attempt in range(max_attempts):
        moved_to_bak = False
        try:
            with open(tmp, "wb") as f:
                torch.save(obj, f)
                f.flush()
                os.fsync(f.fileno())
            if backup and os.path.exists(path):
                os.replace(path, bak)
                moved_to_bak = True
            os.replace(tmp, path)
            return
        except OSError:
            if moved_to_bak and (not os.path.exists(path)) and os.path.exists(bak):
                try:
                    os.replace(bak, path)
                except OSError:
                    pass
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            if attempt + 1 >= max_attempts:
                raise
            time.sleep(0.5 * (2 ** attempt))
        except BaseException:
            if moved_to_bak and (not os.path.exists(path)) and os.path.exists(bak):
                try:
                    os.replace(bak, path)
                except OSError:
                    pass
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            raise

def sanitize_json(obj):
    """递归将 NaN / Inf 转为 None，保证 json.dumps(..., allow_nan=False) 产出合法 RFC-8259 JSON"""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return obj

def has_nonfinite_params(model: torch.nn.Module) -> bool:
    """检查模型参数是否含 NaN/Inf，防污染权重覆盖断点"""
    return any(not torch.isfinite(p).all().item() for p in model.parameters())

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