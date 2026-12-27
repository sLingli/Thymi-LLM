import json
import numpy as np
import torch
import os
from torch.utils.data import Dataset

class PretrainBinDataset(Dataset):

    def __init__(self, bin_path: str, seq_len: int = 2048):
        if seq_len <= 0:
            raise ValueError(f"seq_len 必须为正整数，当前={seq_len}")
        file_size = os.path.getsize(bin_path)
        if file_size % 2 != 0:
            raise ValueError(
                f"二进制语料字节数必须为偶数（uint16），当前 {bin_path} 大小={file_size}"
            )
        self.bin_path = bin_path
        self.seq_len = seq_len
        self.total_tokens = file_size // 2
        self.num_samples = max(0, (self.total_tokens - 1) // seq_len)
        self._mm = None
        self._pid = None

    def _get_memmap(self):
        pid = os.getpid()
        if self._mm is None or self._pid != pid:
            if self._mm is not None:
                self.close()
            self._mm = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
            self._pid = pid
        return self._mm

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_mm"] = None
        state["_pid"] = None
        return state

    def close(self):
        if self._mm is not None:
            mmap_obj = getattr(self._mm, "_mmap", None)
            if mmap_obj is not None:
                mmap_obj.close()
            self._mm = None
        self._pid = None

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx: int):
        if idx < 0 or idx >= self.num_samples:
            raise IndexError(f"PretrainBinDataset 索引越界: idx={idx}, len={self.num_samples}")
        start = idx * self.seq_len
        chunk = self._get_memmap()[start : start + self.seq_len + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y

class SFTDataset(Dataset):

    def __init__(self, data_path: str, tokenizer, max_length: int = 2048, use_think_template: bool = True):
        if max_length <= 0:
            raise ValueError(f"max_length 必须为正整数，当前={max_length}")
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.use_think_template = use_think_template
        self._nl_ids = self.tokenizer.encode("\n").ids
        self._assistant_prefix_str = "<|im_start|>assistant\n"
        self._assistant_prefix_ids = self.tokenizer.encode(self._assistant_prefix_str).ids

        # 仅记录非空 JSONL 行的起始字节偏移与行字节长度（零额外 I/O 支撑长度分桶，且不保留 EOF 哨兵！）
        self._offsets = []
        self._byte_lens = []
        with open(data_path, "rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                if line.strip():
                    self._offsets.append(offset)
                    self._byte_lens.append(len(line))
        self._total = len(self._offsets)

    @property
    def byte_lengths(self) -> list[int]:
        return self._byte_lens

    def __len__(self):
        return self._total

    def _encode_conversations(self, conversations: list):
        input_ids, loss_mask = [], []
        prefix_str = self._assistant_prefix_str
        prefix_ids = self._assistant_prefix_ids
        nl_ids = self._nl_ids

        for turn in conversations:
            role = turn["role"]
            content = turn.get("content")
            if content is None:
                content = ""
            if role == "assistant":
                thinking = turn.get("thinking") or ""
                if content.lstrip().startswith("<think>"):
                    body = f"{content}<|im_end|>"
                elif thinking:
                    body = f"<think>\n{thinking}\n</think>\n{content}<|im_end|>"
                elif self.use_think_template:
                    body = f"<think>\n\n</think>\n{content}<|im_end|>"
                else:
                    body = f"{content}<|im_end|>"

                # 整段编码 assistant 轮次以对齐推理时全串分词（修复前导 \n 触发 \n\n BPE 合并错位）
                full_turn_ids = self.tokenizer.encode(prefix_str + body).ids
                if full_turn_ids[: len(prefix_ids)] == prefix_ids:
                    n_prefix = len(prefix_ids)
                else:
                    n_prefix = 0
                    while (
                        n_prefix < len(prefix_ids)
                        and n_prefix < len(full_turn_ids)
                        and full_turn_ids[n_prefix] == prefix_ids[n_prefix]
                    ):
                        n_prefix += 1

                input_ids.extend(full_turn_ids + nl_ids)
                loss_mask.extend(
                    [0] * n_prefix
                    + [1] * (len(full_turn_ids) - n_prefix)
                    + [0] * len(nl_ids)
                )
            else:
                turn_ids = self.tokenizer.encode(f"<|im_start|>{role}\n{content}<|im_end|>\n").ids
                input_ids.extend(turn_ids)
                loss_mask.extend([0] * len(turn_ids))

        return input_ids, loss_mask

    def __getitem__(self, index: int):
        offset = self._offsets[index]
        with open(self.data_path, "rb") as f:
            f.seek(offset)
            line = f.readline().decode("utf-8")

        item = json.loads(line)
        conversations = item["conversations"]

        input_ids, loss_mask = self._encode_conversations(conversations)
        # 保留 max_length + 1 个 token，错位切片后 X/Y/M 刚好可吃满 max_length！
        input_ids = input_ids[: self.max_length + 1]
        loss_mask = loss_mask[: self.max_length + 1]

        input_ids = np.array(input_ids, dtype=np.int64)
        loss_mask = np.array(loss_mask, dtype=np.float32)
        X = input_ids[:-1]
        Y = input_ids[1:]
        M = loss_mask[1:]

        return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(M)

def sft_collate_fn(batch, pad_id: int = 0, pad_to_multiple: int = 64, max_seq_len: int | None = None):
    xs, ys, ms = zip(*batch)

    raw_max = max(1, max(x.size(0) for x in xs))
    if pad_to_multiple > 1:
        max_len = ((raw_max + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple
    else:
        max_len = raw_max
    if max_seq_len is not None:
        max_len = min(max_len, max_seq_len)

    X = torch.full((len(xs), max_len), pad_id, dtype=torch.long)
    Y = torch.full((len(ys), max_len), pad_id, dtype=torch.long)
    M = torch.zeros(len(ms), max_len, dtype=torch.float)

    for i, (x, y, m) in enumerate(batch):
        n = min(x.size(0), max_len)
        if n > 0:
            X[i, :n] = x[:n]
            Y[i, :n] = y[:n]
            M[i, :n] = m[:n]

    return X, Y, M
        
    
