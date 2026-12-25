import torch
from model.thymi import Thymi_RMSNorm

def test_rmsnorm():
    torch.manual_seed(0)
    norm = Thymi_RMSNorm(dim=64, eps=0.0)      # eps=0 方便做精确数学核对
    x = torch.randn(2, 16, 64)

    # 1. 形状不变
    out = norm(x)
    assert out.shape == x.shape

    # 2. 初始 weight=0 → 缩放 1+0=1 → 每位置均方根必须 ≈ 1.0
    rms = out.pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-5)

    # 3. 专考零中心公式 (1 + weight)：把 weight 填 2.0，RMS 必须变成 3.0！
    with torch.no_grad():
        norm.weight.fill_(2.0)
    rms2 = norm(x).pow(2).mean(-1).sqrt()
    assert torch.allclose(rms2, torch.full_like(rms2, 3.0), atol=1e-5)

    # 4. 专考二代修复的精度坑：bf16 进必须 bf16 出，绝不偷升 fp32！
    x_bf16 = x.to(torch.bfloat16)
    out_bf16 = norm(x_bf16)
    assert out_bf16.dtype == torch.bfloat16, f"精度偷变了: {out_bf16.dtype}"

    # 5. 标准（非零中心）RMSNorm 开关：初始 weight=1，填 2.0 后 RMS 应为 2.0（不是 3.0）
    norm_std = Thymi_RMSNorm(dim=64, eps=0.0, zero_centered=False)
    assert torch.allclose(norm_std.weight, torch.ones_like(norm_std.weight))
    rms_std = norm_std(x).pow(2).mean(-1).sqrt()
    assert torch.allclose(rms_std, torch.ones_like(rms_std), atol=1e-5)
    with torch.no_grad():
        norm_std.weight.fill_(2.0)
    rms_std2 = norm_std(x).pow(2).mean(-1).sqrt()
    assert torch.allclose(rms_std2, torch.full_like(rms_std2, 2.0), atol=1e-5)
    assert norm_std(x_bf16).dtype == torch.bfloat16

    print("✅ Thymi_RMSNorm 全部 5 项体检通过！")

if __name__ == "__main__":
    test_rmsnorm()