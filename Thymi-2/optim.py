import math
import torch

def get_lr(
    step: int,
    total_steps: int,
    lr: float,
    warmup_ratio: float = 0.03,
    decay_ratio: float = 0.15,
    min_lr_ratio: float = 0.1,
    scheduler: str = "wsd",
) -> float:
    if scheduler not in ("wsd", "cosine"):
        raise ValueError(f"不支持的学习率调度器: {scheduler}（可选 'wsd' 或 'cosine'）")
    min_lr = lr * min_lr_ratio
    warmup_steps = int(total_steps * warmup_ratio)
    if warmup_steps > 0 and step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr

    if scheduler == "cosine":
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    # WSD: Warmup -> Stable -> Decay
    decay_steps = max(1, int(total_steps * decay_ratio))
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if step < decay_start:
        return lr
    actual_decay_steps = max(1, total_steps - decay_start)
    progress = (step - decay_start) / actual_decay_steps
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def set_lr(optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr * group.get("lr_scale", 1.0)


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5 步 Newton-Schulz 迭代，将 2D 梯度/动量矩阵近似正交化（奇异值拉齐到 ~1）"""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Kimi Moonlight RMS 匹配版 Muon（仅用于隐藏层 2D 矩阵，显存砍半、与 AdamW 共用 lr）"""

    def __init__(self, params, lr=3e-4, momentum=0.95, weight_decay=0.1, ns_steps=5):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(mu).add_(g)
                # Nesterov 预判动量 + 5 步正交化
                update = zeropower_via_newtonschulz5(g.add(buf, alpha=mu), steps=ns_steps)
                # Decoupled weight decay + Kimi RMS 匹配缩放
                p.mul_(1.0 - lr * wd)
                rms_scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                p.add_(update, alpha=-lr * rms_scale)
        return loss

class MultiOptimizer:

    def __init__(self, optimizers: list):
        self.optimizers = optimizers

    @property
    def param_groups(self):
        # 把所有子优化器的参数组拼成一张大表，让 set_lr() 可以统一调学习率
        return [g for opt in self.optimizers for g in opt.param_groups]

    def zero_grad(self, set_to_none: bool = True):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self):
        for opt in self.optimizers:
            opt.step()

    def state_dict(self):
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state_dict):
        if not isinstance(state_dict, dict) or "optimizers" not in state_dict:
            raise ValueError("MultiOptimizer 断点格式不匹配（缺少 'optimizers' 键，可能与单优化器断点混用）")
        sub_sds = state_dict["optimizers"]
        if not isinstance(sub_sds, list) or len(sub_sds) != len(self.optimizers):
            raise ValueError(
                f"MultiOptimizer 子优化器数量不匹配: 当前={len(self.optimizers)}, 断点={len(sub_sds) if isinstance(sub_sds, list) else type(sub_sds).__name__}"
            )
        for opt, sd in zip(self.optimizers, sub_sds):
            opt.load_state_dict(sd)


def patch_optimizer_fused(state_dict: dict, use_fused: bool) -> None:
    """在 optimizer.load_state_dict 前修正断点 param_groups 的 fused 标志，避免 step 张量滞留错误设备"""
    if not isinstance(state_dict, dict):
        return
    if "optimizers" in state_dict and isinstance(state_dict["optimizers"], list):
        for sub_sd in state_dict["optimizers"]:
            patch_optimizer_fused(sub_sd, use_fused)
        return
    for g in state_dict.get("param_groups", []):
        if isinstance(g, dict) and "fused" in g:
            g["fused"] = bool(use_fused)


def build_optimizer(model, cfg, device: str = "cpu"):
    """
    根据 cfg.optimizer 构建现代优化器：
      - "adamw": Fused AdamW + betas=(0.9, 0.95) + 1D(wd=0) / 2D(wd=0.1) 分组
      - "muon" : 隐藏层 2D 矩阵走 Muon，词表 + 1D Norm 走 Fused AdamW
    """
    use_fused = str(device).startswith("cuda")
    opt_name = cfg.optimizer.lower()

    if opt_name == "adamw":
        decay_params, no_decay_params = [], []
        for _, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim >= 2:
                decay_params.append(p)
            else:
                no_decay_params.append(p)

        param_groups = [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        # 过滤空组，防止某些极简测试模型没有 1D 参数时报错
        param_groups = [g for g in param_groups if g["params"]]
        if not param_groups:
            raise ValueError("模型没有可训练参数，无法构建 AdamW 优化器")
        return torch.optim.AdamW(
            param_groups,
            lr=cfg.learning_rate,
            betas=cfg.betas,
            fused=use_fused,
        )

    elif opt_name == "muon":
        muon_params, adam_decay, adam_no_decay = [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            # 去掉 torch.compile 可能自动加的前缀 "_orig_mod."，防分错篮子！
            clean_name = name.removeprefix("_orig_mod.")
            if p.ndim == 2 and clean_name.startswith("layers."):
                muon_params.append(p)
            elif p.ndim >= 2:
                adam_decay.append(p)
            else:
                adam_no_decay.append(p)

        optimizers = []
        if muon_params:
            optimizers.append(
                Muon(
                    muon_params,
                    lr=cfg.learning_rate,
                    momentum=0.95,
                    weight_decay=cfg.weight_decay,
                )
            )
        adam_groups = [
            {"params": adam_decay, "weight_decay": cfg.weight_decay},
            {"params": adam_no_decay, "weight_decay": 0.0},
        ]
        adam_groups = [g for g in adam_groups if g["params"]]
        if adam_groups:
            optimizers.append(
                torch.optim.AdamW(
                    adam_groups,
                    lr=cfg.learning_rate,
                    betas=cfg.betas,
                    fused=use_fused,
                )
            )
        if not optimizers:
            raise ValueError("模型没有可训练参数，无法构建 Muon 优化器")
        return MultiOptimizer(optimizers)

    else:
        raise ValueError(f"不支持的优化器: {cfg.optimizer}（可选 'adamw' 或 'muon'）")