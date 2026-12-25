import io
import json
import os
import tempfile
from unittest.mock import patch
import numpy as np
import torch

from config.thymi_config import ModelConfig, TrainConfig
from model.thymi import ThymiModel
from optim import get_lr
from tools.train_utils import ResumableRandomSampler, Tee, atomic_save
from train_pretrain import run_pretrain


def test_pretrain_and_resume():
    mcfg = ModelConfig(
        dim=64, n_layers=2, n_heads=4, n_kv_heads=2,
        vocab_size=128, max_seq_len=32, checkpoint_stride=2,
    )

    for opt_name, sched in (("adamw", "wsd"), ("muon", "cosine")):
        with tempfile.TemporaryDirectory() as tmpdir:
            train_bin = os.path.join(tmpdir, "train.bin")
            val_bin = os.path.join(tmpdir, "val.bin")
            out_dir = os.path.join(tmpdir, "ckpt")
            log_dir = os.path.join(tmpdir, "logs")

            # 造 20 条 seq_len=16 的训练块 (20*16+1=321 tok) + 4 条验证块
            rng = np.random.default_rng(42)
            rng.integers(0, 128, size=321, dtype=np.uint16).tofile(train_bin)
            rng.integers(0, 128, size=65, dtype=np.uint16).tofile(val_bin)
            with open(val_bin + ".meta.json", "w", encoding="utf-8") as f:
                json.dump({"bytes_per_token": 2.5}, f)

            base_kwargs = dict(
                data_path=train_bin, val_path=val_bin, out_dir=out_dir,
                batch_size=2, accumulation_steps=2, max_seq_len=16,
                optimizer=opt_name, scheduler=sched, learning_rate=1e-3,
                epochs=1, eval_samples=4, use_compile=False,
                num_workers=0, log_interval=1, eval_interval=2, save_interval=2,
                device="cpu", dtype="float32", seed=42,
            )

            # 第 1 段：从 0 训到第 2 步并存真断点
            res1 = run_pretrain(mcfg, TrainConfig(**base_kwargs, resume=False), log_dir=log_dir, max_steps=2)
            assert res1["step"] == 2 and res1["tokens_seen"] == 128
            assert os.path.exists(os.path.join(out_dir, "pretrain_last.pt"))
            assert os.path.exists(os.path.join(out_dir, "pretrain_best.pth"))

            # 第 2 段：模拟断网重连，从第 2 步真续训到第 4 步
            res2 = run_pretrain(mcfg, TrainConfig(**base_kwargs, resume=True), log_dir=log_dir, max_steps=4)
            assert res2["step"] == 4 and res2["tokens_seen"] == 256
            assert res2["best_val_loss"] < float("inf")
            assert os.path.exists(os.path.join(out_dir, "pretrain_last.pt.bak")), "双槽断点 .bak 未生成！"

            # 验存盘纯权重干净无 '_orig_mod.'，可直接灌回新模型
            fresh = ThymiModel(mcfg)
            fresh.load_state_dict(
                torch.load(os.path.join(out_dir, "pretrain_final.pth"), map_location="cpu", weights_only=True)
            )

            # 验 metrics.jsonl 包含 run_start / eval(带BPB) / train(pad=0%)，且分段续训 LR 连续无跳变
            with open(os.path.join(log_dir, "metrics.jsonl"), "r", encoding="utf-8") as f:
                events = [json.loads(line) for line in f]
            event_types = {e["event"] for e in events}
            assert {"run_start", "eval", "train"}.issubset(event_types), f"缺少事件: {event_types}"
            eval_events = [e for e in events if e["event"] == "eval"]
            assert any(e.get("val_bpb", 0) > 0 for e in eval_events), "未算出 val_bpb！"
            train_events = [e for e in events if e["event"] == "train"]
            assert all(e["pad_waste_pct"] == 0.0 for e in train_events)
            # 20 样本 / (2*2) = 全量 total_steps=5，--max-steps 不应改写 LR 曲线
            for te in train_events:
                expected_lr = get_lr(te["step"] - 1, 5, 1e-3, 0.03, 0.15, scheduler=sched)
                assert abs(te["lr"] - expected_lr) < 1e-12, f"分段续训 LR 跳变: step={te['step']} {te['lr']} != {expected_lr}"

        print(f"✅ [{opt_name} + {sched}] 预训练 + 断点续训 + .bak + LR 连续性 + BPB 全通过！")


def test_empty_val_guard():
    mcfg = ModelConfig(dim=64, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=128, max_seq_len=32)
    with tempfile.TemporaryDirectory() as tmpdir:
        train_bin = os.path.join(tmpdir, "train.bin")
        tiny_val = os.path.join(tmpdir, "tiny_val.bin")
        out_dir = os.path.join(tmpdir, "ckpt")
        log_dir = os.path.join(tmpdir, "logs")

        np.arange(100, dtype=np.uint16).tofile(train_bin)
        np.arange(5, dtype=np.uint16).tofile(tiny_val)  # 长度 < 17，凑不够 1 条验证样本

        cfg = TrainConfig(
            data_path=train_bin, val_path=tiny_val, out_dir=out_dir,
            batch_size=2, accumulation_steps=2, max_seq_len=16,
            use_compile=False, num_workers=0, log_interval=1, eval_interval=1, save_interval=1,
            device="cpu", dtype="float32", resume=False,
        )
        res = run_pretrain(mcfg, cfg, log_dir=log_dir, max_steps=1)
        assert res["best_val_loss"] == float("inf"), f"空验证集误判为最优了: {res['best_val_loss']}"
        assert not os.path.exists(os.path.join(out_dir, "pretrain_best.pth")), "空验证集误存了假 best.pth！"

    print("✅ 空验证集防呆护栏通过（绝不误存假 best.pth）！")


def test_cross_batch_resume_equivalence():
    """验证跨卡等效总批续训 (4×1 连续 vs 4×1 -> 2×2 续训) 权重与步数等价"""
    mcfg = ModelConfig(dim=64, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=128, max_seq_len=32)
    for opt_name, tol in (("adamw", 1e-6), ("muon", 5e-4)):
        with tempfile.TemporaryDirectory() as tmpdir:
            train_bin = os.path.join(tmpdir, "train.bin")
            rng = np.random.default_rng(7)
            rng.integers(0, 128, size=20 * 16 + 1, dtype=np.uint16).tofile(train_bin)

            common = dict(
                data_path=train_bin, val_path="", max_seq_len=16,
                optimizer=opt_name, scheduler="wsd", learning_rate=1e-3,
                epochs=1, use_compile=False, num_workers=0,
                log_interval=10, eval_interval=0, save_interval=10,
                device="cpu", dtype="float32", seed=42,
            )
            out_full = os.path.join(tmpdir, "full")
            r_full = run_pretrain(
                mcfg,
                TrainConfig(**common, out_dir=out_full, batch_size=4, accumulation_steps=1, resume=False),
                log_dir=os.path.join(tmpdir, "l_full"),
            )

            out_split = os.path.join(tmpdir, "split")
            r_p1 = run_pretrain(
                mcfg,
                TrainConfig(**common, out_dir=out_split, batch_size=4, accumulation_steps=1, resume=False),
                log_dir=os.path.join(tmpdir, "l_split"),
                max_steps=2,
            )
            r_p2 = run_pretrain(
                mcfg,
                TrainConfig(**common, out_dir=out_split, batch_size=2, accumulation_steps=2, resume=True),
                log_dir=os.path.join(tmpdir, "l_split"),
            )
            assert r_full["step"] == r_p2["step"] == 5 and r_p1["step"] == 2
            assert r_full["tokens_seen"] == r_p2["tokens_seen"] == 320
            sd_full = torch.load(os.path.join(out_full, "pretrain_final.pth"), map_location="cpu", weights_only=True)
            sd_split = torch.load(os.path.join(out_split, "pretrain_final.pth"), map_location="cpu", weights_only=True)
            max_diff = max((sd_full[k] - sd_split[k]).abs().max().item() for k in sd_full)
            assert max_diff < tol, f"[{opt_name}] 跨批续训权重偏差过大: {max_diff} >= {tol}"
            print(f"✅ [{opt_name}] 跨批等效续训 (4×1 → 2×2) 通过！(max_diff={max_diff:.2e})")


def test_nan_circuit_breaker_and_guards():
    """验证 NaN 连续熔断拒绝覆盖断点、合法 JSONL、极小数据集报错、atomic_save/Tee/Sampler 韧性"""
    mcfg = ModelConfig(dim=64, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=128, max_seq_len=32)
    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. atomic_save backup + 重试 + Tee 降级保活 + Sampler 分块等价
        ckpt_p = os.path.join(tmpdir, "demo.pt")
        atomic_save({"v": 1}, ckpt_p, backup=True)
        atomic_save({"v": 2}, ckpt_p, backup=True)
        assert torch.load(ckpt_p, map_location="cpu", weights_only=True)["v"] == 2
        assert torch.load(ckpt_p + ".bak", map_location="cpu", weights_only=True)["v"] == 1
        assert not os.path.exists(ckpt_p + ".tmp")

        class BrokenStream:
            def write(self, data):
                raise OSError("Drive FUSE disconnected")
            def flush(self):
                raise OSError("Drive FUSE disconnected")

        primary = io.StringIO()
        tee = Tee(primary, BrokenStream())
        assert tee.write("hello") == 5
        tee.flush()
        assert primary.getvalue() == "hello"
        assert hasattr(tee, "isatty")

        s_full = list(ResumableRandomSampler(500, seed=99, start_index=0))
        s_mid = list(ResumableRandomSampler(500, seed=99, start_index=123))
        assert s_full[123:] == s_mid and len(s_mid) == 377

        # 2. 极小数据集 (< batch_size * accum_steps) 必须报错而非静默 0 步
        tiny_bin = os.path.join(tmpdir, "tiny.bin")
        np.arange(40, dtype=np.uint16).tofile(tiny_bin)  # 仅 2 块 < 4
        try:
            run_pretrain(
                mcfg,
                TrainConfig(
                    data_path=tiny_bin, val_path="", out_dir=os.path.join(tmpdir, "tiny_out"),
                    batch_size=2, accumulation_steps=2, max_seq_len=16,
                    use_compile=False, num_workers=0, device="cpu", dtype="float32", resume=False,
                ),
                log_dir=os.path.join(tmpdir, "tiny_log"),
            )
            raise AssertionError("极小数据集未拦截！")
        except AssertionError as e:
            assert "小于单步等效批大小" in str(e)

        # 3. NaN 连续 10 步熔断：写入合法 JSONL、中止训练且不覆盖已有健康断点
        train_bin = os.path.join(tmpdir, "nan_train.bin")
        np.random.default_rng(1).integers(0, 128, size=60 * 16 + 1, dtype=np.uint16).tofile(train_bin)
        out_dir = os.path.join(tmpdir, "nan_ckpt")
        log_dir = os.path.join(tmpdir, "nan_log")
        base_cfg = dict(
            data_path=train_bin, val_path="", out_dir=out_dir,
            batch_size=2, accumulation_steps=2, max_seq_len=16,
            optimizer="muon", scheduler="wsd", learning_rate=1e-3,
            epochs=1, use_compile=False, num_workers=0,
            log_interval=1, eval_interval=0, save_interval=1,
            device="cpu", dtype="float32", seed=42,
        )
        # 先正常跑 1 步落盘健康断点
        r_ok = run_pretrain(mcfg, TrainConfig(**base_cfg, resume=False), log_dir=log_dir, max_steps=1)
        assert r_ok["step"] == 1
        healthy_before = torch.load(os.path.join(out_dir, "pretrain_last.pt"), map_location="cpu", weights_only=True)

        # 续训期间强制前向返回 NaN loss，触发连续 10 步熔断
        orig_forward = ThymiModel.forward
        def nan_forward(self, tokens, targets=None, loss_mask=None, past_kvs=None, use_cache=False):
            logits, loss, kvs = orig_forward(self, tokens, targets=targets, loss_mask=loss_mask, past_kvs=past_kvs, use_cache=use_cache)
            if targets is not None:
                loss = loss * float("nan")
            return logits, loss, kvs

        with patch.object(ThymiModel, "forward", nan_forward):
            r_nan = run_pretrain(mcfg, TrainConfig(**base_cfg, resume=True), log_dir=log_dir)
        assert r_nan.get("aborted_nan") is True and r_nan["step"] == 1
        healthy_after = torch.load(os.path.join(out_dir, "pretrain_last.pt"), map_location="cpu", weights_only=True)
        assert healthy_after["step"] == healthy_before["step"] == 1
        assert all(torch.isfinite(v).all() for v in healthy_after["model"].values())

        # 校验 metrics.jsonl 严格符合 RFC-8259（不含非法 NaN 字面量）且含 10 条 nan_skip
        with open(os.path.join(log_dir, "metrics.jsonl"), "r", encoding="utf-8") as f:
            raw_lines = [line.strip() for line in f if line.strip()]
        assert all("NaN" not in line and "Infinity" not in line for line in raw_lines)
        nan_skips = [json.loads(line) for line in raw_lines if json.loads(line)["event"] == "nan_skip"]
        assert len(nan_skips) == 10

    print("✅ NaN 连续熔断、断点防染毒、合法 JSONL、atomic_save/.bak、Tee 保活与极小数据集护栏全通过！")


if __name__ == "__main__":
    test_pretrain_and_resume()
    test_empty_val_guard()
    test_cross_batch_resume_equivalence()
    test_nan_circuit_breaker_and_guards()