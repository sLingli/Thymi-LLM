import json
import numpy as np
import torch
import os
from torch.utils.data import Dataset

class PretrainBinDataset(Dataset):

    def __init__(self, bin_path: str, seq_len: int = 2048):
        self.bin_path = bin_path
        self.seq_len = seq_len
        self.total_tokens = os.path.getsize(bin_path) // 2
        self.num_samples = max(0, (self.total_tokens - 1) // seq_len)
        self._mm = None 

    def _get_memmap(self):
        if self._mm is None:
            self._mm = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        return self._mm

    def close(self):
        self._mm = None

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx: int):
        start = idx * self.seq_len
        chunk = self._get_memmap()[start : start + self.seq_len + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y

class SFTDataset(Dataset):

    def __init__(self, data_path: str, tokenizer, max_length: int = 2048, use_think_template: bool = True):
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.use_think_template = use_think_template

        self._offsets = [0]
        with open(data_path, "rb") as f:
            while f.readline():
                self._offsets.append(f.tell())
        self._total = len(self._offsets) - 1

    def __len__(self):
        return self._total

    def _encode_conversations(self, conversations: list):
        input_ids, loss_mask = [], []
        nl_ids = self.tokenizer.encode("\n").ids

        for turn in conversations:
            role = turn["role"]
            content = turn["content"]
            if role == "assistant":
                prefix_ids = self.tokenizer.encode("<|im_start|>assistant\n").ids
                thinking = turn.get("thinking", "")
                if "<think>" in content:
                    body = f"{content}<|im_end|>"
                elif thinking:
                    body = f"<think>\n{thinking}\n</think>\n{content}<|im_end|>"
                elif self.use_think_template:
                    body = f"<think>\n\n</think>\n{content}<|im_end|>"
                else:
                    body = f"{content}<|im_end|>"
                body_ids = self.tokenizer.encode(body).ids

                input_ids.extend(prefix_ids + body_ids + nl_ids)
                loss_mask.extend([0] * len(prefix_ids) + [1] * len(body_ids) + [0] * len(nl_ids))
            else:
                turn_ids = self.tokenizer.encode(f"<|im_start|>{role}\n{content}<|im_end|>\n").ids
                input_ids.extend(turn_ids)
                loss_mask.extend([0] * len(turn_ids))

        return input_ids, loss_mask

    def __getitem__(self, index: int):
            
            with open(self.data_path, "rb") as f:
                f.seek(self._offsets[index])
                line = f.readline().decode("utf-8")
    
            item = json.loads(line)
            conversations = item["conversations"]
    
            input_ids, loss_mask = self._encode_conversations(conversations)
            input_ids = input_ids[: self.max_length]
            loss_mask = loss_mask[: self.max_length]

            input_ids = np.array(input_ids, dtype=np.int64)
            loss_mask = np.array(loss_mask, dtype=np.float32)
            X = input_ids[:-1]
            Y = input_ids[1:]
            M = loss_mask[1:]

            return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(M)

def sft_collate_fn(batch, pad_id=0, pad_to_multiple=64):
        
        xs, ys, ms = zip(*batch)                    

        raw_max = max(x.size(0) for x in xs)
        if pad_to_multiple > 1:
            max_len = ((raw_max + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple
        else:
            max_len = raw_max
        
        X = torch.full((len(xs), max_len), pad_id, dtype=torch.long)
        Y = torch.full((len(ys), max_len), pad_id, dtype=torch.long)
        M = torch.zeros(len(ms), max_len, dtype=torch.float)
        
        for i, (x, y, m) in enumerate(batch):
            n = x.size(0)
            X[i, :n] = x
            Y[i, :n] = y
            M[i, :n] = m
        
        return X, Y, M
        
    
