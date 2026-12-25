import torch
from model.thymi import precompute_rope, apply_rotary_pos_emb


def test_rope():
    torch.manual_seed(0)
    cos, sin = precompute_rope(rotary_dim=32, max_seq_len=256, theta=100000.0)

    # ---- 1. 形状 & bf16 精度（顺便测 GQA：Q=12头, K=4头）----
    q_bf16 = torch.randn(2, 12, 16, 64, dtype=torch.bfloat16)
    k_bf16 = torch.randn(2, 4, 16, 64, dtype=torch.bfloat16)
    q_out, k_out = apply_rotary_pos_emb(q_bf16, k_bf16, cos[:16], sin[:16])

    assert q_out.shape == q_bf16.shape and k_out.shape == k_bf16.shape
    assert q_out.dtype == torch.bfloat16 and k_out.dtype == torch.bfloat16

    # ---- 2. Partial RoPE 专属检查：后 32 维绝对没被碰过！----
    assert torch.equal(q_out[..., 32:], q_bf16[..., 32:])
    assert torch.equal(k_out[..., 32:], k_bf16[..., 32:])

    # ---- 3. 用 fp32 精确测：保长性 + 相对位置不变性 ----
    qf = torch.randn(2, 12, 16, 64)
    kf = torch.randn(2, 4, 16, 64)
    qf_out, kf_out = apply_rotary_pos_emb(qf, kf, cos[:16], sin[:16])

    # 3a. 旋转不能改变向量长度（L2 范数不变）
    assert torch.allclose(qf_out.norm(dim=-1), qf.norm(dim=-1), atol=1e-5)

    # 3b. RoPE 灵魂：距离都是 4，位置 (3,7) 的点积必须等于 (100,104) 的点积！
    u = torch.randn(1, 1, 1, 64)   # 造 1 个词的 Q 向量
    v = torch.randn(1, 1, 1, 64)   # 造 1 个词的 K 向量
    u3, _ = apply_rotary_pos_emb(u, u, cos[3:4], sin[3:4])
    _, v7 = apply_rotary_pos_emb(v, v, cos[7:8], sin[7:8])
    dot_3_7 = (u3 * v7).sum()

    u100, _ = apply_rotary_pos_emb(u, u, cos[100:101], sin[100:101])
    _, v104 = apply_rotary_pos_emb(v, v, cos[104:105], sin[104:105])
    dot_100_104 = (u100 * v104).sum()

    assert torch.allclose(dot_3_7, dot_100_104, atol=1e-4), f"点积不等: {dot_3_7} vs {dot_100_104}"

    # ---- 4. KV Cache 偏移一致性：整句算完取第 7 位 == 只算第 7 位 ----
    q_full, k_full = apply_rotary_pos_emb(qf[:, :, :10, :], kf[:, :, :10, :], cos[:10], sin[:10])
    q_pos7, k_pos7 = apply_rotary_pos_emb(qf[:, :, 7:8, :], kf[:, :, 7:8, :], cos[7:8], sin[7:8])

    assert torch.allclose(q_full[:, :, 7:8, :], q_pos7, atol=1e-5)
    assert torch.allclose(k_full[:, :, 7:8, :], k_pos7, atol=1e-5)

    # ---- 5. 非法参数拦截：奇数 rotary_dim / 非正维度必须报错 ----
    for bad_dim, bad_len in [(5, 16), (0, 16), (-4, 16), (32, 0)]:
        try:
            precompute_rope(rotary_dim=bad_dim, max_seq_len=bad_len)
            raise AssertionError(f"应当拦截非法参数: rotary_dim={bad_dim}, max_seq_len={bad_len}")
        except ValueError:
            pass

    # ---- 6. 纯 bf16 输入（含 cos/sin）也按 fp32 旋转再回转 bf16，保长误差受控 ----
    q_bf_out, k_bf_out = apply_rotary_pos_emb(q_bf16, k_bf16, cos[:16].to(torch.bfloat16), sin[:16].to(torch.bfloat16))
    assert q_bf_out.dtype == torch.bfloat16 and k_bf_out.dtype == torch.bfloat16
    assert torch.equal(q_bf_out[..., 32:], q_bf16[..., 32:])
    assert torch.allclose(q_bf_out.float().norm(dim=-1), q_bf16.float().norm(dim=-1), atol=5e-2)

    print("✅ Thymi-2 RoPE 全部 6 项体检通过！")


if __name__ == "__main__":
    test_rope()