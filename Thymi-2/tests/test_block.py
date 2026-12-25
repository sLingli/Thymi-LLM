import torch
from config.thymi_config import ModelConfig
from model.thymi import Thymi_MLP, DecoderLayer, precompute_rope


def test_mlp():
    torch.manual_seed(0)
    # 1. 造小号配置和假输入（跑得快，还能精确验公式）
    cfg = ModelConfig(dim=128, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=64)
    mlp = Thymi_MLP(cfg)
    x = torch.randn(2, 8, cfg.dim)

    # 2. 跑一遍
    out = mlp(x)

    # 3. assert 抓虫：形状 + 参数量（融合后依然是 3 * dim * hidden_dim）
    assert out.shape == x.shape, f"形状错啦: {out.shape}"
    n_params = sum(p.numel() for p in mlp.parameters())
    expected = 3 * cfg.dim * cfg.hidden_dim
    assert n_params == expected, f"参数量对不上: {n_params} != {expected}"
    print(f"✅ Thymi_MLP 通过！(hidden_dim={cfg.hidden_dim}, params={n_params:,})")


def test_decoder_layer():
    torch.manual_seed(0)
    cfg = ModelConfig(dim=128, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=64)
    layer = DecoderLayer(cfg).eval()

    rotary_dim = int(cfg.head_dim * cfg.partial_rotary_factor)
    cos, sin = precompute_rope(rotary_dim, cfg.max_seq_len, cfg.rope_theta)
    x = torch.randn(2, 8, cfg.dim)

    # ---- 1. 整句前向 + 默认不返回 KV ----
    out_full, kv = layer(x, (cos[:8], sin[:8]), past_kv=None, use_cache=False)
    assert out_full.shape == x.shape
    assert kv is None

    # ---- 2. 真实聊天流程模拟：Prefill(前5个词) + Decode(后3个词逐字吐) ----
    out_pre, past_kv = layer(x[:, :5], (cos[:5], sin[:5]), past_kv=None, use_cache=True)
    outs = [out_pre]
    for t in range(5, 8):
        ot, past_kv = layer(x[:, t : t + 1], (cos[t : t + 1], sin[t : t + 1]),
                            past_kv=past_kv, use_cache=True)
        outs.append(ot)
    out_cached = torch.cat(outs, dim=1)
    assert torch.allclose(out_full, out_cached, atol=1e-4), (
        f"整层 KV Cache 不一致！最大误差={(out_full - out_cached).abs().max().item()}"
    )

    # ---- 3. bfloat16 精度不炸（注意：模型权重和输入都要转 bf16）----
    layer_bf16 = DecoderLayer(cfg).to(torch.bfloat16)
    x_bf16 = torch.randn(2, 8, cfg.dim, dtype=torch.bfloat16)
    out_bf16, _ = layer_bf16(x_bf16, (cos[:8], sin[:8]))
    assert out_bf16.dtype == torch.bfloat16, f"精度偷变了: {out_bf16.dtype}"
    assert torch.isfinite(out_bf16).all(), "bf16 输出里出现 NaN/Inf！"

    # ---- 4. 反向传播体检：每个参数都要有正常梯度 ----
    layer.train()
    out_train, _ = layer(x, (cos[:8], sin[:8]))
    out_train.sum().backward()
    for name, p in layer.named_parameters():
        assert p.grad is not None, f"{name} 断梯了（没有梯度）！"
        assert torch.isfinite(p.grad).all(), f"{name} 梯度炸了！"

    # ---- 5. 分块续写（Prefill 4 + Chunk 4）等价性 & 非零中心/无 QK-Norm 配置 ----
    layer.eval()
    out_p4, kv4 = layer(x[:, :4], (cos[:4], sin[:4]), past_kv=None, use_cache=True)
    out_c4, _ = layer(x[:, 4:8], (cos[4:8], sin[4:8]), past_kv=kv4, use_cache=True)
    assert torch.allclose(torch.cat([out_p4, out_c4], dim=1), out_full, atol=1e-4)

    cfg_alt = ModelConfig(
        dim=128, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=64,
        zero_centered_norm=False, use_qk_norm=False,
    )
    layer_alt = DecoderLayer(cfg_alt).eval()
    assert not layer_alt.attn_norm.zero_centered and not layer_alt.ffn_norm.zero_centered
    assert isinstance(layer_alt.attention.q_norm, torch.nn.Identity)
    out_alt, _ = layer_alt(x, (cos[:8], sin[:8]))
    assert out_alt.shape == x.shape and torch.isfinite(out_alt).all()

    print("✅ DecoderLayer 全部 5 项硬核体检通过！")


if __name__ == "__main__":
    test_mlp()
    test_decoder_layer()