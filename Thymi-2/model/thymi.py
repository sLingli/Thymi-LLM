import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from config.thymi_config import ModelConfig

class Thymi_RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self._norm(x.float())
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)

# RoPE

def precompute_rope(rotary_dim: int, max_seq_len: int, theta: float = 100000.0):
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
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]

    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)

    q_embed = torch.cat([q_embed, q_pass], dim=-1)
    k_embed = torch.cat([k_embed, k_pass], dim=-1)
    return q_embed.type_as(q), k_embed.type_as(k)

#注意力

class Attention(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.head_dim = getattr(config, "head_dim", config.dim // config.n_heads)
        self.num_key_value_groups = config.n_heads // config.n_kv_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.dropout
        self.is_causal = True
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
        self.q_norm = Thymi_RMSNorm(self.head_dim, eps=config.norm_eps)  
        self.k_norm = Thymi_RMSNorm(self.head_dim, eps=config.norm_eps)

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

        T_q = query_states.size(2)
        is_causal = (past_kv is None) and (T_q > 1)
        attn_output = F.scaled_dot_product_attention(
            query_states, key_states, value_states,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=is_causal,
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
        self.attn_norm = Thymi_RMSNorm(config.dim, config.norm_eps)
        self.attention = Attention(config)
        self.ffn_norm = Thymi_RMSNorm(config.dim, config.norm_eps)
        self.ffn = Thymi_MLP(config)

    def forward(self, x, position_embeddings, past_kv = None, use_cache = False):
        attn_out, new_kv = self.attention(self.attn_norm(x), position_embeddings, past_kv=past_kv, use_cache=use_cache)
        h = x + attn_out
        out = h + self.ffn(self.ffn_norm(h))
        return out, new_kv
