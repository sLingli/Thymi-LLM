from dataclasses import dataclass
from typing import Tuple

@dataclass
class ModelConfig:
    dim: int = 768
    n_layers: int = 14
    n_heads: int = 12
    n_kv_heads: int = 4
    vocab_size: int = 32000
    max_seq_len: int = 2048
    dropout: float = 0.0

    multiple_of: int = 64
    norm_eps: float = 1e-6
    zero_centered_norm: bool = True
    use_qk_norm: bool = True
    residual_scale: bool = True
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    checkpoint_stride: int = 0
    rope_theta: float = 100000.0
    partial_rotary_factor: float = 0.5

    def __post_init__(self):
        assert self.n_heads % self.n_kv_heads == 0, \
                    f"n_heads({self.n_heads}) 必须能整除 n_kv_heads({self.n_kv_heads})"
        assert self.dim % self.n_heads == 0, \
                    f"dim({self.dim}) 必须能整除 n_heads({self.n_heads})"
        assert self.head_dim % 2 == 0
        assert self.vocab_size % 64 == 0
        
    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads
        
    @property
    def n_rep(self) -> int:
        return self.n_heads // self.n_kv_heads
        
    @property
    def hidden_dim(self) -> int:
        h = int(2 * (4 * self.dim) / 3)
        return self.multiple_of * ((h + self.multiple_of - 1) // self.multiple_of)

@dataclass
class TrainConfig:
    # ---- 1. 二代二进制数据路径（后面配合 uint16 memmap 使用）----
    data_path: str = "data/processed/pretrain.bin"
    val_path: str = "data/processed/val.bin"

    # ---- 2. Batch（注意算 Tokens/Step = 8 × 16 × 2048 ≈ 26万 tok/步）----
    batch_size: int = 8
    accumulation_steps: int = 16
    max_seq_len: int = 2048

    # ---- 3. 优化器（二代支持 Fused AdamW 精调三件套 + 预留 Muon 切换）----
    optimizer: str = "adamw"                  
    learning_rate: float = 3e-4
    betas: Tuple[float, float] = (0.9, 0.95) 
    weight_decay: float = 0.1                
    grad_clip: float = 1.0

    # ---- 4. 学习率调度（WSD：Warmup -> Stable -> Decay）----
    scheduler: str = "wsd"                    
    warmup_ratio: float = 0.03               
    decay_ratio: float = 0.15                

    # ---- 5. 验证与系统优化开关 ----
    eval_samples: int = 1024                
    use_compile: bool = True                  

    # ---- 6. 调度/日志频率 ----
    epochs: int = 1
    log_interval: int = 20
    eval_interval: int = 500
    save_interval: int = 500

    # --- 7. 硬件与存档 ----
    device: str = 'cuda'
    dtype: str = 'bfloat16'
    num_workers: int = 4
    out_dir: str = 'ckpt'
    seed: int = 42
    resume: bool = True


if __name__ == "__main__":
    cfg = ModelConfig()
    tcfg = TrainConfig()

    emb = cfg.vocab_size * cfg.dim
    if not cfg.tie_word_embeddings:
        emb = emb * 2

    kv_dim = cfg.n_kv_heads * cfg.head_dim
    attn_per_layer = 2 * cfg.dim * cfg.dim + 2 * cfg.dim * kv_dim

    if cfg.use_qk_norm:
        qk_norm_per_layer = 2 * cfg.head_dim
    else:
        qk_norm_per_layer = 0

    ffn_per_layer = 3 * cfg.dim * cfg.hidden_dim
    norm_per_layer = 2 * cfg.dim
    final_norm = cfg.dim

    total = emb + cfg.n_layers * (attn_per_layer + qk_norm_per_layer + ffn_per_layer + norm_per_layer) + final_norm

    tokens_per_step = tcfg.batch_size * tcfg.accumulation_steps * tcfg.max_seq_len

    print(f"结构: dim={cfg.dim}, layers={cfg.n_layers}, hidden={cfg.hidden_dim}, vocab={cfg.vocab_size}")
    print(f"精确参数量: {total:,} ({total / 1e6:.2f}M)")
    print(f"Chinchilla 1:20 基准: {total * 20 / 1e9:.2f}B tokens")
    print(f"每优化步 Tokens: {tokens_per_step:,} ({tokens_per_step / 1e3:.1f}k tok/step)")