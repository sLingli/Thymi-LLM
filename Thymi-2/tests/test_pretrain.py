import json
import os
import tempfile
import numpy as np
import torch

from config.thymi_config import ModelConfig, TrainConfig
from model.thymi import ThymiModel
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

            # 验存盘纯权重干净无 '_orig_mod.'，可直接灌回新模型
            fresh = ThymiModel(mcfg)
            fresh.load_state_dict(torch.load(os.path.join(out_dir, "pretrain_final.pth"), map_location="cpu"))

            # 验 metrics.jsonl 包含 run_start / eval(带BPB) / train(pad=0%)
            with open(os.path.join(log_dir, "metrics.jsonl"), "r", encoding="utf-8") as f:
                events = [json.loads(line) for line in f]
            event_types = {e["event"] for e in events}
            assert {"run_start", "eval", "train"}.issubset(event_types), f"缺少事件: {event_types}"
            eval_events = [e for e in events if e["event"] == "eval"]
            assert any(e.get("val_bpb", 0) > 0 for e in eval_events), "未算出 val_bpb！"
            train_events = [e for e in events if e["event"] == "train"]
            assert all(e["pad_waste_pct"] == 0.0 for e in train_events)

        print(f"✅ [{opt_name} + {sched}] 预训练 + 断点续训 + BPB + 权重重载全通过！")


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


if __name__ == "__main__":
    test_pretrain_and_resume()
    test_empty_val_guard()