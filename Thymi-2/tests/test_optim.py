import copy
import torch
import torch.nn as nn
from config.thymi_config import ModelConfig, TrainConfig
from model.thymi import ThymiModel
from optim import Muon, MultiOptimizer, build_optimizer, get_lr, patch_optimizer_fused, set_lr


def test_lr_schedulers():
    # total=1000: Warmup 30 步 -> Stable 820 步 -> Decay 150 步 (从 850 步开始退火)
    lr = 3e-4
    assert abs(get_lr(0, 1000, lr) - 1e-5) < 1e-9, "Warmup 第 0 步不对"
    assert abs(get_lr(29, 1000, lr) - lr) < 1e-9, "Warmup 终点没到峰值"
    assert get_lr(500, 1000, lr) == lr, "WSD 平台期应该稳在峰值 lr！"
    assert abs(get_lr(925, 1000, lr) - (lr + lr * 0.1) / 2) < 1e-7, "WSD 退火中点不对"
    assert abs(get_lr(1000, 1000, lr) - lr * 0.1) < 1e-9, "WSD 终点没落到 min_lr"

    # 同时验 Cosine 模式
    cos_mid = get_lr(515, 1000, lr, scheduler="cosine")
    assert lr * 0.1 < cos_mid < lr, "Cosine 中段不在区间内"
    print("✅ 1. WSD（预热→平台→退火）与 Cosine 学习率曲线全部精准通过！")


def test_param_groups():
    cfg = ModelConfig(dim=64, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=128, max_seq_len=32)
    model = ThymiModel(cfg)
    total_params = model.count_parameters()

    # (a) Fused AdamW 分组验真
    opt_adam = build_optimizer(model, TrainConfig(optimizer="adamw", weight_decay=0.1), device="cpu")
    counted = sum(p.numel() for g in opt_adam.param_groups for p in g["params"])
    assert counted == total_params, f"AdamW 参数总数对不上: {counted} != {total_params}"
    for g in opt_adam.param_groups:
        for p in g["params"]:
            if p.ndim < 2:
                assert g["weight_decay"] == 0.0, "1D Norm 参数被误施权重衰减了！"

    # (b) 混合 Muon 分组验真
    opt_muon = build_optimizer(model, TrainConfig(optimizer="muon", weight_decay=0.1), device="cpu")
    assert isinstance(opt_muon, MultiOptimizer) and isinstance(opt_muon.optimizers[0], Muon)
    counted_m = sum(p.numel() for g in opt_muon.param_groups for p in g["params"])
    assert counted_m == total_params, f"Muon 参数总数对不上: {counted_m} != {total_params}"
    # 确认词表没被错塞进 Muon，而是留在 AdamW
    muon_ids = {id(p) for g in opt_muon.optimizers[0].param_groups for p in g["params"]}
    assert id(model.tok_embeddings.weight) not in muon_ids, "词表误进 Muon 了！"

    # 验 set_lr 对 MultiOptimizer 全组生效
    set_lr(opt_muon, 1.23e-4)
    assert all(g["lr"] == 1.23e-4 for g in opt_muon.param_groups)
    print(f"✅ 2. AdamW / Muon 参数分组零漏零重、1D 零衰减、词表隔离全通过！(total={total_params:,})")


def test_adamw_vs_muon_and_checkpoint():
    torch.manual_seed(42)
    mcfg = ModelConfig(dim=64, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=128, max_seq_len=32)
    base_model = ThymiModel(mcfg)
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))

    results = {}
    for opt_name in ("adamw", "muon"):
        model = copy.deepcopy(base_model)
        tcfg = TrainConfig(optimizer=opt_name, learning_rate=3e-3, weight_decay=0.1)
        opt = build_optimizer(model, tcfg, device="cpu")

        losses = []
        for step in range(15):
            opt.zero_grad(set_to_none=True)
            _, loss, _ = model(x, targets=y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())

        assert losses[-1] < losses[0] - 1.0, f"{opt_name} 没收敛！{losses[0]:.3f} -> {losses[-1]:.3f}"
        results[opt_name] = (losses[0], losses[-1])

        # 验断点 state_dict 存盘与无缝重载
        sd = opt.state_dict()
        opt2 = build_optimizer(model, tcfg, device="cpu")
        opt2.load_state_dict(sd)
        opt2.zero_grad(set_to_none=True)
        _, loss2, _ = model(x, targets=y)
        loss2.backward()
        opt2.step()

    print(
        f"✅ 3. 15 步同台擂台赛 + 断点重载全通过！\n"
        f"      AdamW: {results['adamw'][0]:.3f} -> {results['adamw'][1]:.3f}\n"
        f"      Muon : {results['muon'][0]:.3f} -> {results['muon'][1]:.3f}"
    )


def test_scheduler_and_optimizer_guards():
    # 1. warmup + decay > total_steps 时 WSD 分母按实际剩余步归一化，且未知 scheduler 抛 ValueError
    lr = 1e-3
    mid = get_lr(75, 100, lr, warmup_ratio=0.5, decay_ratio=0.8, min_lr_ratio=0.1, scheduler="wsd")
    assert abs(mid - (lr + lr * 0.1) / 2) < 1e-7, f"重叠 WSD 退火中点不对: {mid}"
    try:
        get_lr(0, 100, lr, scheduler="unknown")
        raise AssertionError("未知 scheduler 未抛 ValueError")
    except ValueError:
        pass

    # 2. layers.* 中的 3D 参数不误入 Muon；无 layers.* 的模型不因空 Muon 崩溃
    class MixedDimModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Conv1d(4, 4, kernel_size=3, bias=False), nn.Linear(4, 4, bias=False)])
            self.head = nn.Linear(4, 4, bias=False)

    mixed = MixedDimModel()
    opt_mixed = build_optimizer(mixed, TrainConfig(optimizer="muon"), device="cpu")
    muon_ids = {id(p) for g in opt_mixed.optimizers[0].param_groups for p in g["params"]}
    assert id(mixed.layers[0].weight) not in muon_ids, "3D Conv1d 权重误入 Muon！"
    assert id(mixed.layers[1].weight) in muon_ids, "2D Linear 权重未进入 Muon！"

    no_layers = nn.Sequential(nn.Linear(8, 8))
    opt_nl = build_optimizer(no_layers, TrainConfig(optimizer="muon"), device="cpu")
    assert len(opt_nl.optimizers) == 1 and isinstance(opt_nl.optimizers[0], torch.optim.AdamW)

    # 3. MultiOptimizer.load_state_dict 键/长度校验 + patch_optimizer_fused
    bad_sd = opt_nl.optimizers[0].state_dict()
    try:
        opt_mixed.load_state_dict(bad_sd)
        raise AssertionError("错配单优化器 state_dict 未被拦截")
    except ValueError:
        pass
    try:
        opt_mixed.load_state_dict({"optimizers": [bad_sd]})
        raise AssertionError("子优化器数量不匹配未被拦截")
    except ValueError:
        pass

    sd_multi = opt_mixed.state_dict()
    patch_optimizer_fused(sd_multi, True)
    assert all(g["fused"] is True for g in sd_multi["optimizers"][1]["param_groups"] if "fused" in g)
    patch_optimizer_fused(sd_multi, False)
    assert all(g["fused"] is False for g in sd_multi["optimizers"][1]["param_groups"] if "fused" in g)
    print("✅ 4. 调度器边界、3D/空层 Muon 路由、MultiOptimizer 校验与 fused 修正全通过！")


if __name__ == "__main__":
    test_lr_schedulers()
    test_param_groups()
    test_adamw_vs_muon_and_checkpoint()
    test_scheduler_and_optimizer_guards()