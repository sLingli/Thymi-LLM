import torch
from config.thymi_config import ModelConfig
from model.thymi import Attention, precompute_rope


def test_attention():
    torch.manual_seed(0)
    # 用小尺寸快速测，保持 GQA 比例 (12Q/4KV 或 6Q/2KV) 和 Partial RoPE (0.5)
    cfg = ModelConfig(dim=128, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=64)
    attn = Attention(cfg).eval()   # eval() 关掉 dropout，方便精确数值比对

    rotary_dim = int(cfg.head_dim * cfg.partial_rotary_factor)
    cos, sin = precompute_rope(rotary_dim=rotary_dim, max_seq_len=cfg.max_seq_len, theta=cfg.rope_theta)

    # ---- 1. 形状 & bf16 精度不偷变 ----
    attn_bf16 = Attention(cfg).eval().to(torch.bfloat16)
    x_bf16 = torch.randn(2, 12, cfg.dim, dtype=torch.bfloat16)
    out_bf16, kv = attn_bf16(x_bf16, (cos[:12], sin[:12]), past_kv=None, use_cache=False)
    assert out_bf16.shape == x_bf16.shape
    assert out_bf16.dtype == torch.bfloat16, f"精度偷变了: {out_bf16.dtype}"
    assert kv is None

    # ---- 2. 因果遮罩严检：把第 8 个词乱改，前 8 个词 (0..7) 的输出必须一字不变！----
    x = torch.randn(2, 12, cfg.dim)
    x_mod = x.clone()
    x_mod[:, 8:, :] = torch.randn_like(x_mod[:, 8:, :]) * 10.0   # 故意狂改未来位置
    out1, _ = attn(x, (cos[:12], sin[:12]))
    out2, _ = attn(x_mod, (cos[:12], sin[:12]))
    assert torch.allclose(out1[:, :8, :], out2[:, :8, :], atol=1e-5), "未来信息泄漏了！"

    # ---- 3. 终极核验：整句一次算 == KV Cache 逐字生成！（测 RoPE 偏移 + GQA + is_causal 开关）----
    past_kv = None
    step_outputs = []
    for t in range(12):
        xt = x[:, t : t + 1, :]                         # 每次只喂 1 个词: (B, 1, D)
        pos_t = (cos[t : t + 1], sin[t : t + 1])        # 精确切第 t 位的旋转表
        ot, past_kv = attn(xt, pos_t, past_kv=past_kv, use_cache=True)
        step_outputs.append(ot)

    out_cached = torch.cat(step_outputs, dim=1)         # 把 12 步拼回 (B, 12, D)
    assert torch.allclose(out_cached, out1, atol=1e-4), (
        f"KV Cache 与整句前向不一致！最大误差={(out_cached - out1).abs().max().item()}"
    )

    # ---- 4. 确认 KV Cache 存的是压缩后的 KV 头数 (2头，不是 Q 的 4头！) ----
    k_cache, v_cache = past_kv
    assert k_cache.shape == (2, cfg.n_kv_heads, 12, cfg.head_dim)
    assert v_cache.shape == (2, cfg.n_kv_heads, 12, cfg.head_dim)

    # ---- 5. 多轮/分块续写（past_kv 非空且 T_q > 1）：绝不泄露未来信息，且与整句前向完全等价 ----
    out_pre, kv_pre = attn(x[:, :5], (cos[:5], sin[:5]), past_kv=None, use_cache=True)
    out_chunk, _ = attn(x[:, 5:12], (cos[5:12], sin[5:12]), past_kv=kv_pre, use_cache=True)
    out_chunk_mod, _ = attn(x_mod[:, 5:12], (cos[5:12], sin[5:12]), past_kv=kv_pre, use_cache=True)
    # x_mod 改动了全局 pos 8..11（即新块内 pos 3..6），新块内 pos 0..2（全局 5..7）必须丝毫不变！
    assert torch.allclose(out_chunk[:, :3, :], out_chunk_mod[:, :3, :], atol=1e-5), (
        f"past_kv + T_q>1 泄露未来信息！最大误差={(out_chunk[:, :3, :] - out_chunk_mod[:, :3, :]).abs().max().item()}"
    )
    out_two_stage = torch.cat([out_pre, out_chunk], dim=1)
    assert torch.allclose(out_two_stage, out1, atol=1e-4), (
        f"past_kv + T_q>1 与整句前向不一致！最大误差={(out_two_stage - out1).abs().max().item()}"
    )

    # ---- 6. use_qk_norm=False 真实生效，且未用属性已清理 ----
    assert not hasattr(attn, "scaling") and not hasattr(attn, "is_causal")
    cfg_no_qk = ModelConfig(dim=128, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=64, use_qk_norm=False)
    attn_no_qk = Attention(cfg_no_qk).eval()
    assert isinstance(attn_no_qk.q_norm, torch.nn.Identity)
    assert isinstance(attn_no_qk.k_norm, torch.nn.Identity)
    assert sum(p.numel() for p in attn_no_qk.parameters()) == sum(p.numel() for p in attn.parameters()) - 2 * cfg.head_dim
    out_no_qk, _ = attn_no_qk(x, (cos[:12], sin[:12]))
    assert out_no_qk.shape == x.shape

    print("✅ Thymi-2 Gated GQA Attention + SDPA + KV Cache 全部 6 项硬核体检通过！")


if __name__ == "__main__":
    test_attention()