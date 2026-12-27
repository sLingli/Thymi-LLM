import json
import os
import sys
import tempfile
import torch

from config.thymi_config import ModelConfig, TrainConfig
from model.thymi import ThymiModel
from optim import get_lr
from tokenizer.train_tokenizer import build_tokenizer, train
from train_sft import parse_args, run_sft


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
        assert os.path.exists(os.path.join(out_dir, "sft_last.pt.bak")), "SFT 双槽断点 .bak 未生成！"

        # 4. 验 sft_final.pth 可严格加载 + sft_metrics.jsonl 事件完整 + 分段续训 LR 连续无跳变
        fresh = ThymiModel(mcfg)
        fresh.load_state_dict(
            torch.load(os.path.join(out_dir, "sft_final.pth"), map_location="cpu", weights_only=True),
            strict=True,
        )
        with open(os.path.join(log_dir, "sft_metrics.jsonl"), "r", encoding="utf-8") as f:
            records_log = [json.loads(line) for line in f]
        events = {e["event"] for e in records_log}
        assert {"sft_start", "sft_eval", "sft"}.issubset(events), f"缺少事件: {events}"
        # 16 条样本 / (2*2) * 2 epochs = total_steps=8
        for se in [e for e in records_log if e["event"] == "sft"]:
            expected_lr = get_lr(se["step"] - 1, 8, 5e-4, 0.03, 0.15, scheduler="cosine")
            assert abs(se["lr"] - expected_lr) < 1e-12, f"SFT 分段续训 LR 跳变: step={se['step']} {se['lr']} != {expected_lr}"

    print("✅ Thymi-2 双模思考 SFT + 独立验证 + 真断点续训 + .bak + LR 连续性全部通过！")


def test_sft_zero_mask_and_non_mult64_and_cli():
    """验证 SFT 跳过全 0 loss_mask 微批、非 64 倍数 seq_len 不越界、按 ans_toks 加权等价与 CLI 默认关 compile"""
    # 1. CLI 默认关闭 torch.compile，--compile 开启
    orig_argv = sys.argv
    try:
        sys.argv = ["train_sft.py", "--ckpt", "dummy.pth"]
        assert parse_args().compile is False
        sys.argv = ["train_sft.py", "--ckpt", "dummy.pth", "--compile"]
        assert parse_args().compile is True
    finally:
        sys.argv = orig_argv

    # 2. 非 64 倍数 max_seq_len=100 + 含超长截断全 0 loss_mask 样本
    mcfg = ModelConfig(dim=64, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=512, max_seq_len=100)
    with tempfile.TemporaryDirectory() as tmpdir:
        tok_path = os.path.join(tmpdir, "tokenizer.json")
        corpus = ["计算 加法 回答 很长的前缀内容 答案是 42 思考过程 详细步骤"] * 12
        tok = build_tokenizer()
        train(tok, corpus, vocab_size=512, min_frequency=2)
        tok.save(tok_path)

        base_ckpt = os.path.join(tmpdir, "base.pth")
        torch.save(ThymiModel(mcfg).state_dict(), base_ckpt)

        zero_mask_rec = {
            "conversations": [
                {"role": "user", "content": "很长的前缀内容 " * 120},
                {"role": "assistant", "content": "被截断的回答"},
            ]
        }
        valid_rec = {
            "conversations": [
                {"role": "user", "content": "计算"},
                {"role": "assistant", "thinking": "思考过程", "content": "答案是 42"},
            ]
        }
        train_path = os.path.join(tmpdir, "sft_edge.jsonl")
        with open(train_path, "w", encoding="utf-8") as f:
            # 交替写入全 0 mask 样本与正常样本，共 8 条
            for r in [zero_mask_rec, zero_mask_rec, valid_rec, valid_rec] * 2:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        out_dir = os.path.join(tmpdir, "ckpt")
        log_dir = os.path.join(tmpdir, "logs")
        cfg = TrainConfig(
            data_path=train_path, val_path="", out_dir=out_dir,
            batch_size=2, accumulation_steps=2, max_seq_len=100,
            optimizer="adamw", scheduler="cosine", learning_rate=5e-4,
            epochs=1, use_compile=False, num_workers=0,
            log_interval=1, eval_interval=0, save_interval=1,
            device="cpu", dtype="float32", seed=42, resume=False,
        )
        res = run_sft(mcfg, cfg, ckpt_path=base_ckpt, tokenizer_path=tok_path, log_dir=log_dir)
        assert res["step"] >= 1, f"应至少完成 1 步有效更新，实际={res['step']}"

        # 3. 验证按 ans_toks 加权梯度累积 (bs=1×accum=2 vs bs=2×accum=1) 权重等价
        short_rec = {"conversations": [{"role": "user", "content": "计算"}, {"role": "assistant", "content": "42"}]}
        long_rec = {
            "conversations": [
                {"role": "user", "content": "计算"},
                {"role": "assistant", "thinking": "详细步骤 思考过程 " * 8, "content": "答案是 42 详细步骤"},
            ]
        }
        eq_path = os.path.join(tmpdir, "sft_eq.jsonl")
        with open(eq_path, "w", encoding="utf-8") as f:
            for r in [short_rec, long_rec]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        out_a = os.path.join(tmpdir, "eq_a")
        out_b = os.path.join(tmpdir, "eq_b")
        common = dict(
            data_path=eq_path, val_path="", max_seq_len=100,
            optimizer="adamw", scheduler="cosine", learning_rate=5e-4,
            epochs=1, use_compile=False, num_workers=0,
            log_interval=10, eval_interval=0, save_interval=10,
            device="cpu", dtype="float32", seed=42, resume=False,
        )
        run_sft(mcfg, TrainConfig(**common, out_dir=out_a, batch_size=2, accumulation_steps=1), ckpt_path=base_ckpt, tokenizer_path=tok_path, log_dir=os.path.join(tmpdir, "la"))
        run_sft(mcfg, TrainConfig(**common, out_dir=out_b, batch_size=1, accumulation_steps=2), ckpt_path=base_ckpt, tokenizer_path=tok_path, log_dir=os.path.join(tmpdir, "lb"))
        sd_a = torch.load(os.path.join(out_a, "sft_final.pth"), map_location="cpu", weights_only=True)
        sd_b = torch.load(os.path.join(out_b, "sft_final.pth"), map_location="cpu", weights_only=True)
        max_diff = max((sd_a[k] - sd_b[k]).abs().max().item() for k in sd_a)
        assert max_diff < 1e-5, f"ans_toks 加权梯度累积不等价: max_diff={max_diff}"

    print(f"✅ SFT 全 0 mask 跳过、非 64 倍数 seq_len 截断、ans_toks 梯度加权等价 (max_diff={max_diff:.2e}) 与 CLI 默认关 compile 全通过！")


def test_length_bucket_sampler():
    from tools.train_utils import ResumableLengthBucketSampler, ResumableRandomSampler
    import random

    rng = random.Random(0)
    lengths = [rng.randint(60, 2000) for _ in range(515)]
    bs = 8

    # 1. 确定性与精确续训切片（0 重 0 漏）
    s_full = list(ResumableLengthBucketSampler(lengths, batch_size=bs, seed=42, start_index=0))
    assert len(s_full) == 515 and set(s_full) == set(range(515))
    s_part = list(ResumableLengthBucketSampler(lengths, batch_size=bs, seed=42, start_index=64))
    assert s_part == s_full[64:]

    # 2. 对比随机拼批，分桶后平均批内 Padding 浪费应大幅下降
    def calc_pad_ratio(order):
        pad, tot = 0, 0
        for i in range(0, (len(order) // bs) * bs, bs):
            ls = [lengths[idx] for idx in order[i : i + bs]]
            m = max(ls)
            pad += sum(m - x for x in ls)
            tot += m * bs
        return pad / tot

    rand_order = list(ResumableRandomSampler(len(lengths), seed=42))
    rand_pad = calc_pad_ratio(rand_order)
    bucket_pad = calc_pad_ratio(s_full)
    assert bucket_pad < rand_pad * 0.25, f"长度分桶未显著降低 Padding: rand={rand_pad:.3f}, bucket={bucket_pad:.3f}"
    print(f"✅ 长度分桶采样器通过！批内 Padding 浪费由 {rand_pad*100:.1f}% 暴降至 {bucket_pad*100:.1f}%（确定性续训 0 重 0 漏）")


if __name__ == "__main__":
    test_length_bucket_sampler()
    test_sft_and_resume()
    test_sft_zero_mask_and_non_mult64_and_cli()