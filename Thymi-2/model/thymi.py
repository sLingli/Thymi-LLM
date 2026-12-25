import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from config.thymi_config import ModelConfig
from torch.utils.checkpoint import checkpoint

class Thymi_RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, zero_centered: bool = True):
        super().__init__()
        self.eps = eps
        self.zero_centered = zero_centered
        self.weight = nn.Parameter(
            torch.zeros(dim) if zero_centered else torch.ones(dim)
        )

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self._norm(x.float())
        scale = (1.0 + self.weight.float()) if self.zero_centered else self.weight.float()
        output = output * scale
        return output.type_as(x)

# RoPE

def precompute_rope(rotary_dim: int, max_seq_len: int, theta: float = 100000.0):
    if rotary_dim <= 0 or rotary_dim % 2 != 0:
        raise ValueError(f"rotary_dim({rotary_dim}) 必须为正偶数")
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len({max_seq_len}) 必须大于 0")
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2).float() / rotary_dim))
    t = torch.arange(max_seq_len).float()
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()

def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]     # 前半截 (Dh/2)
    x2 = x[..., x.shape[-1] // 2 :]     # 后半截 (Dh/2)
    return torch.cat((-x2, x1), dim=-1) # 拼成 [-x2, +x1]

def apply_rotary_pos_emb(q, k, cos, sin):
    cos = cos.float()[None, None, :, :]
    sin = sin.float()[None, None, :, :]

    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim].float(), q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim].float(), k[..., rotary_dim:]

    q_embed = ((q_rot * cos) + (rotate_half(q_rot) * sin)).type_as(q)
    k_embed = ((k_rot * cos) + (rotate_half(k_rot) * sin)).type_as(k)

    q_embed = torch.cat([q_embed, q_pass], dim=-1)
    k_embed = torch.cat([k_embed, k_pass], dim=-1)
    return q_embed, k_embed

#注意力

class Attention(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.head_dim = getattr(config, "head_dim", config.dim // config.n_heads)
        self.num_key_value_groups = config.n_heads // config.n_kv_heads
        self.attention_dropout = config.dropout
        self.use_qk_norm = config.use_qk_norm
        self.q_proj = nn.Linear(
            config.dim, config.n_heads * self.head_dim * 2, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.dim, config.n_kv_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.dim, config.n_kv_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.n_heads * self.head_dim, config.dim, bias=config.attention_bias
        )
        if config.use_qk_norm:
            self.q_norm = Thymi_RMSNorm(
                self.head_dim, eps=config.norm_eps, zero_centered=config.zero_centered_norm
            )
            self.k_norm = Thymi_RMSNorm(
                self.head_dim, eps=config.norm_eps, zero_centered=config.zero_centered_norm
            )
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)

        query_states = self.q_norm(query_states).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            key_states = torch.cat([past_k, key_states], dim=2)  
            value_states = torch.cat([past_v, value_states], dim=2)
        new_kv = (key_states, value_states) if use_cache else None

        if past_kv is None:
            # 恒传静态 bool True（T_q==1 时 1×1 下三角掩码等价于无掩码），
            # 避免动态 T 下 T_q > 1 变成 SymBool 导致 torch.compile 整帧回退 eager
            attn_output = F.scaled_dot_product_attention(
                query_states, key_states, value_states,
                dropout_p=self.attention_dropout if self.training else 0.0,
                is_causal=True,
                enable_gqa=(self.num_key_value_groups > 1),
            )
        else:
            T_q = query_states.size(2)
            T_k = key_states.size(2)
            attn_mask = None
            if T_q > 1:
                past_len = T_k - T_q
                q_pos = torch.arange(past_len, T_k, device=query_states.device).unsqueeze(1)
                k_pos = torch.arange(T_k, device=query_states.device).unsqueeze(0)
                attn_mask = k_pos <= q_pos
            attn_output = F.scaled_dot_product_attention(
                query_states, key_states, value_states,
                attn_mask=attn_mask,
                dropout_p=self.attention_dropout if self.training else 0.0,
                is_causal=False,
                enable_gqa=(self.num_key_value_groups > 1),
            )
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(*input_shape, -1)
        attn_output = attn_output * torch.sigmoid(gate) 
        attn_output = self.o_proj(attn_output)
        return attn_output, new_kv

#FFN

class Thymi_MLP(nn.Module):
    def __init__(self, config:ModelConfig):
        super().__init__()
        self.gate_up_proj = nn.Linear(config.dim, config.hidden_dim * 2, bias=False)
        self.down_proj = nn.Linear(config.hidden_dim, config.dim, bias=False)

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)

#Decoder Layer

class DecoderLayer(nn.Module):

    def __init__(self, config:ModelConfig):
        super().__init__()
        self.attn_norm = Thymi_RMSNorm(config.dim, config.norm_eps, zero_centered=config.zero_centered_norm)
        self.attention = Attention(config)
        self.ffn_norm = Thymi_RMSNorm(config.dim, config.norm_eps, zero_centered=config.zero_centered_norm)
        self.ffn = Thymi_MLP(config)

    def forward(self, x, position_embeddings, past_kv = None, use_cache = False):
        attn_out, new_kv = self.attention(self.attn_norm(x), position_embeddings, past_kv=past_kv, use_cache=use_cache)
        h = x + attn_out
        out = h + self.ffn(self.ffn_norm(h))
        return out, new_kv

#ThymiModel

class ThymiModel(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.tok_embeddings = nn.Embedding(config.vocab_size, config.dim)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([DecoderLayer(config) for _ in range(config.n_layers)])
        self.norm = Thymi_RMSNorm(config.dim, config.norm_eps, zero_centered=config.zero_centered_norm)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)

        rotary_dim = int(config.head_dim * config.partial_rotary_factor)
        cos, sin = precompute_rope(rotary_dim, config.max_seq_len, config.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.apply(self._init_weights)
        if config.residual_scale:
            std = 0.02 / math.sqrt(2 * config.n_layers)
            for layer in self.layers:
                nn.init.normal_(layer.attention.o_proj.weight, mean=0.0, std=std)
                nn.init.normal_(layer.ffn.down_proj.weight, mean=0.0, std=std)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        # 防止 model.to(bf16/fp16) 把 RoPE 旋转表永久量化掉精度，始终保持 fp32 在目标设备上
        if (
            hasattr(self, "cos")
            and self.cos.dtype in (torch.float16, torch.bfloat16)
            and self.cos.device.type != "meta"
        ):
            rotary_dim = int(self.config.head_dim * self.config.partial_rotary_factor)
            cos, sin = precompute_rope(rotary_dim, self.config.max_seq_len, self.config.rope_theta)
            self.cos = cos.to(device=self.cos.device, dtype=torch.float32)
            self.sin = sin.to(device=self.sin.device, dtype=torch.float32)
        return self

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, Thymi_RMSNorm):
            if module.zero_centered:
                nn.init.zeros_(module.weight)
            else:
                nn.init.ones_(module.weight)

    def forward(self, tokens, targets=None, loss_mask=None, past_kvs=None, use_cache=False, last_only=False):

        B, T = tokens.shape
        if T == 0:
            raise ValueError("输入序列长度 T 不能为 0")

        start_pos = past_kvs[0][0].size(2) if past_kvs is not None else 0
        if start_pos + T > self.config.max_seq_len:
            raise ValueError(
                f"序列总长度 start_pos({start_pos}) + T({T}) = {start_pos + T} "
                f"超过 max_seq_len({self.config.max_seq_len})"
            )

        h = self.dropout(self.tok_embeddings(tokens))
        pos_emb = (self.cos[start_pos : start_pos + T], self.sin[start_pos : start_pos + T])

        new_kvs = [] if use_cache else None
        for i, layer in enumerate(self.layers):
            past_kv = past_kvs[i] if past_kvs is not None else None
            use_ckpt = (
                self.training
                and not use_cache
                and self.config.checkpoint_stride > 0
                and (i % self.config.checkpoint_stride == 0)
                        )
            if use_ckpt:
                h, new_kv = checkpoint(layer, h, pos_emb, past_kv, use_cache, use_reentrant=False)
            else:
                h, new_kv = layer(h, pos_emb, past_kv=past_kv, use_cache=use_cache)
            if use_cache:
                new_kvs.append(new_kv)
        h = self.norm(h)
        if targets is not None:
            loss = self._chunked_cross_entropy(h, targets, loss_mask)
            return None, loss, new_kvs
        else:
            logits = self.lm_head(h[:, -1:, :] if last_only else h)
            return logits, None, new_kvs

    def _chunked_cross_entropy(
        self, h: torch.Tensor, targets: torch.Tensor, loss_mask=None, chunk_size: int = 1024
    ) -> torch.Tensor:
        h_flat = h.reshape(-1, h.size(-1))       # (N, D)
        t_flat = targets.reshape(-1)             # (N,)
        m_flat = loss_mask.reshape(-1).float() if loss_mask is not None else None

        def _chunk_loss(h_c, t_c, m_c):
            logits_c = self.lm_head(h_c)    
            loss_c = F.cross_entropy(logits_c.float(), t_c, reduction="none")
            return (loss_c * m_c).sum() if m_c is not None else loss_c.sum()

        total_loss = h.new_zeros((), dtype=torch.float32)
        N = h_flat.size(0)
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            h_c = h_flat[start:end]
            t_c = t_flat[start:end]
            m_c = m_flat[start:end] if m_flat is not None else None
            if self.training:
                chunk_sum = checkpoint(_chunk_loss, h_c, t_c, m_c, use_reentrant=False)
            else:
                chunk_sum = _chunk_loss(h_c, t_c, m_c)
            total_loss = total_loss + chunk_sum

        if m_flat is not None:
            denom = m_flat.sum().clamp(min=1.0)
        else:
            denom = (t_flat != -100).sum().clamp(min=1).float()
        return total_loss / denom

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def generate(
        self, 
        idx: torch.Tensor, 
        max_new_tokens: int, 
        temperature: float = 1.0, 
        top_k: Optional[int] = None, 
        top_p: Optional[float] = None, 
        repetition_penalty: float = 1.0, 
        eos_token_id: Optional[int] = None, 
        think_end_id: Optional[int] = None, 
        max_think_tokens: Optional[int] = None,
    ) -> torch.Tensor:
        if idx.ndim != 2 or idx.size(0) == 0 or idx.size(1) == 0:
            raise ValueError(f"idx 必须为非空二维张量 (B, T)，当前形状: {tuple(idx.shape)}")
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens({max_new_tokens}) 不能为负数")
        if repetition_penalty <= 0.0:
            raise ValueError(f"repetition_penalty({repetition_penalty}) 必须大于 0")
        if top_k is not None and top_k < 0:
            raise ValueError(f"top_k({top_k}) 不能为负数")
        if think_end_id is not None and max_think_tokens is not None and max_think_tokens <= 0:
            raise ValueError(f"max_think_tokens({max_think_tokens}) 必须大于 0")

        B = idx.size(0)
        past_kvs = None
        idx_next = idx
        finished = torch.zeros(B, dtype=torch.bool, device=idx.device)
        thinking_done = torch.zeros(B, dtype=torch.bool, device=idx.device)

        was_training = self.training
        self.eval()
        try:
            for step in range(max_new_tokens):
                if past_kvs is None:
                    inp = idx[:, -self.config.max_seq_len:]
                else:
                    if past_kvs[0][0].size(2) >= self.config.max_seq_len:
                        break
                    inp = idx_next

                logits, _, past_kvs = self(inp, past_kvs=past_kvs, use_cache=True, last_only=True)
                logits = logits[:, -1, :].float()

                if repetition_penalty != 1.0:
                    scores = logits.gather(1, idx)
                    penalized = torch.where(
                        scores < 0,
                        scores * repetition_penalty,
                        scores / repetition_penalty,
                    )
                    logits = logits.scatter(1, idx, penalized)

                if temperature <= 1e-6:
                    idx_next = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    logits = (logits - logits.amax(dim=-1, keepdim=True)) / temperature
                    if top_k is not None and top_k > 0:
                        k = min(top_k, logits.size(-1))
                        v, _ = torch.topk(logits, k)
                        logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
                    if top_p is not None and 0.0 < top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                        remove_mask = cum_probs > top_p
                        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
                        remove_mask[..., 0] = False
                        indices_to_remove = remove_mask.scatter(1, sorted_indices, remove_mask)
                        logits = logits.masked_fill(indices_to_remove, float("-inf"))
                    probs = F.softmax(logits, dim=-1)
                    idx_next = torch.multinomial(probs, num_samples=1)

                if think_end_id is not None and max_think_tokens is not None:
                    force_close = (~thinking_done) & (~finished) & (step == max_think_tokens - 1)
                    if force_close.any():
                        idx_next = torch.where(
                            force_close.unsqueeze(-1),
                            torch.full_like(idx_next, think_end_id),
                            idx_next,
                        )
                    thinking_done = thinking_done | ((~finished) & (idx_next.squeeze(-1) == think_end_id))

                if eos_token_id is not None:
                    idx_next = torch.where(
                        finished.unsqueeze(-1),
                        torch.full_like(idx_next, eos_token_id),
                        idx_next,
                    )

                idx = torch.cat([idx, idx_next], dim=1)
                if eos_token_id is not None:
                    finished = finished | (idx_next.squeeze(-1) == eos_token_id)
                    if finished.all():
                        break
        finally:
            if was_training:
                self.train()

        return idx