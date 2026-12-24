import json
import os
import tempfile
import torch

from config.thymi_config import ModelConfig, TrainConfig
from model.thymi import ThymiModel
from tokenizer.train_tokenizer import build_tokenizer, train
from train_sft import run_sft


def test_sft_and_resume():
    mcfg = ModelConfig(
        dim=64, n_layers=2, n_heads=4, n_kv_heads=2,
        vocab_size=512, max_seq_len=128, checkpoint_stride=2,
    )

    records = [
        {
            "conversations": [
                {"role": "user", "content": "计算 12 + 34"},
                {"role": "assistant", "thinking": "个位 2+4=6，十位 1+3=4。", "content": "答案是 46。"},
                {"role": "user", "content": "再加 10 呢？"},
                {"role": "assistant", "content": "等于 56。"},
            ]
        },
        {
            "conversations": [
                {"role": "user", "content": "你好，你是谁？"},
                {"role": "assistant", "content": "我是 Thymi-2，苔花如米小，也学牡丹开。"},
            ]
        },
    ] * 8  # 16 条训练样本

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. 准备迷你分词器 + 模拟预训练底座权重
        tok_path = os.path.join(tmpdir, "tokenizer.json")
        corpus = ["计算 12 + 34 个位 2+4=6 十位 1+3=4 答案是 46 再加 10 呢 等于 56 你好 我是 Thymi-2 苔花如米小 也学牡丹开"] * 8
        tok = build_tokenizer()
        train(tok, corpus, vocab_size=512, min_frequency=2)
        tok.save(tok_path)

        base_ckpt = os.path.join(tmpdir, "pretrain_best.pth")
        torch.save(ThymiModel(mcfg).state_dict(), base_ckpt)

        train_path = os.path.join(tmpdir, "sft.jsonl")
        val_path = os.path.join(tmpdir, "sft_val.jsonl")
        with open(train_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(val_path, "w", encoding="utf-8") as f:
            for r in records[:2]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        out_dir = os.path.join(tmpdir, "ckpt")
        log_dir = os.path.join(tmpdir, "logs")
        base_kwargs = dict(
            data_path=train_path, val_path=val_path, out_dir=out_dir,
            batch_size=2, accumulation_steps=2, max_seq_len=128,
            optimizer="adamw", scheduler="cosine", learning_rate=5e-4,
            epochs=2, use_compile=False, num_workers=0,
            log_interval=1, eval_interval=2, save_interval=2,
            device="cpu", dtype="float32", seed=42,
        )

        # 2. 第 1 段：加载预训练底座，训 2 步存 SFT 真断点
        res1 = run_sft(mcfg, TrainConfig(**base_kwargs, resume=False), ckpt_path=base_ckpt, tokenizer_path=tok_path, log_dir=log_dir, max_steps=2)
        assert res1["step"] == 2
        assert os.path.exists(os.path.join(out_dir, "sft_last.pt"))
        assert os.path.exists(os.path.join(out_dir, "sft_best.pth"))

        # 3. 第 2 段：模拟断网，从第 2 步真续训到第 4 步
        res2 = run_sft(mcfg, TrainConfig(**base_kwargs, resume=True), ckpt_path=base_ckpt, tokenizer_path=tok_path, log_dir=log_dir, max_steps=4)
        assert res2["step"] == 4
        assert res2["best_val_loss"] < float("inf")

        # 4. 验 sft_final.pth 可严格加载 + sft_metrics.jsonl 事件完整
        fresh = ThymiModel(mcfg)
        fresh.load_state_dict(torch.load(os.path.join(out_dir, "sft_final.pth"), map_location="cpu"), strict=True)
        with open(os.path.join(log_dir, "sft_metrics.jsonl"), "r", encoding="utf-8") as f:
            events = {json.loads(line)["event"] for line in f}
        assert {"sft_start", "sft_eval", "sft"}.issubset(events), f"缺少事件: {events}"

    print("✅ Thymi-2 双模思考 SFT + 独立验证 + 真断点续训全部通过！")


if __name__ == "__main__":
    test_sft_and_resume()