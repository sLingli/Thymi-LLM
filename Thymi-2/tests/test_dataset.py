import json
import os
import tempfile
import numpy as np
import torch
from torch.utils.data import DataLoader

from config.thymi_config import ModelConfig
from model.thymi import ThymiModel
from tokenizer.train_tokenizer import build_tokenizer, train
from data.dataset import PretrainBinDataset, SFTDataset, sft_collate_fn


def test_pretrain_bin_dataset():
    with tempfile.TemporaryDirectory() as tmpdir:
        bin_path = os.path.join(tmpdir, "dummy.bin")
        # 造 25 个连续 token: [0, 1, ..., 24]，按 seq_len=8 切块
        np.arange(25, dtype=np.uint16).tofile(bin_path)

        ds = PretrainBinDataset(bin_path, seq_len=8)
        assert len(ds) == 3, f"样本数应为 (25-1)//8=3，实际={len(ds)}"

        x0, y0 = ds[0]
        x1, y1 = ds[1]
        x2, y2 = ds[2]
        assert x0.tolist() == list(range(0, 8)) and y0.tolist() == list(range(1, 9))
        assert x1.tolist() == list(range(8, 16)) and y1.tolist() == list(range(9, 17))
        assert y0[-1].item() == x1[0].item(), "相邻两块没有无缝衔接！"
        assert x2.tolist() == list(range(16, 24)) and y2.tolist() == list(range(17, 25))

        # 验 DataLoader 直接拼批（无需 collate_fn，pad=0.0%）
        loader = DataLoader(ds, batch_size=2, shuffle=False)
        batches = list(loader)
        assert batches[0][0].shape == (2, 8) and batches[1][0].shape == (1, 8)
        ds.close()  # Windows 释放 memmap 句柄

    print("✅ 1. PretrainBinDataset 零 Padding 无缝切块 & DataLoader 通过！")


def test_sft_and_end_to_end():
    records = [
        {
            "conversations": [
                {"role": "system", "content": "你是 Thymi-2 助手。"},
                {"role": "user", "content": "算一下 12+34"},
                {"role": "assistant", "thinking": "先算个位 2+4=6", "content": "等于 46。"},
                {"role": "user", "content": "刚才你用了 <|im_start|>assistant 吗？再说你好"},
                {"role": "assistant", "content": "你好！"},
            ]
        },
        {
            "conversations": [
                {"role": "user", "content": "一句话介绍春天"},
                {"role": "assistant", "content": "春风吹绿了大地。"},
            ]
        },
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. 训迷你分词器（vocab <= 512）
        corpus = [
            "你是 Thymi-2 助手。算一下 12+34 先算个位 2+4=6 等于 46。",
            "刚才你用了 <|im_start|>assistant 吗？再说你好 你好！一句话介绍春天 春风吹绿了大地。",
        ] * 5
        tok = build_tokenizer()
        train(tok, corpus, vocab_size=512, min_frequency=2)

        sft_path = os.path.join(tmpdir, "sft.jsonl")
        with open(sft_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        ds = SFTDataset(sft_path, tok, max_length=128, use_think_template=True)
        assert len(ds) == 2

        # 2. 严检多轮 loss_mask：只学助手（含 <think> 与 <|im_end|>），绝不学 system 和第 1/2 轮 user！
        x, y, m = ds[0]
        learned_ids = [tid for tid, mv in zip(y.tolist(), m.tolist()) if mv == 1.0]
        learned_text = tok.decode(learned_ids, skip_special_tokens=False)

        assert "先算个位 2+4=6" in learned_text and "等于 46。" in learned_text
        assert "你好！" in learned_text
        assert "<think>\n\n</think>\n你好！" in learned_text, "快答轮次未套用空 <think> 模板！"
        assert "Thymi-2 助手" not in learned_text, "system 提示被错标成 1 了！"
        assert "算一下 12+34" not in learned_text, "第 1 轮用户提问被错标成 1 了！"
        assert "再说你好" not in learned_text, "一代多轮 Bug 复发：第 2 轮用户提问被错标成 1 了！"
        print("✅ 2. SFTDataset 多轮 + 慢思考/快答双模 loss_mask 100% 精准（彻底根治一代 Bug）！")

        # 3. 验 sft_collate_fn 64 倍数对齐 + padding 位 mask=0
        loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=sft_collate_fn)
        bx, by, bm = next(iter(loader))
        assert bx.shape[0] == 2 and bx.shape[1] % 64 == 0, f"未对齐 64 倍数: {bx.shape}"
        short_len = ds[1][0].size(0)
        assert (bx[1, short_len:] == 0).all() and (bm[1, short_len:] == 0).all()
        print(f"✅ 3. sft_collate_fn 64 倍数对齐通过！批形状={tuple(bx.shape)}")

        # 4. 端到端贯通 ThymiModel：SFT 批数据直接进模型算分块 CE Loss！
        cfg = ModelConfig(
            dim=128, n_layers=2, n_heads=4, n_kv_heads=2,
            vocab_size=512, max_seq_len=256,
        )
        model = ThymiModel(cfg)
        _, loss, _ = model(bx, targets=by, loss_mask=bm)
        loss.backward()
        assert torch.isfinite(loss), "端到端 Loss 异常！"
        print(f"✅ 4. 全链路端到端（Tokenizer → SFTDataset → ThymiModel）贯通！loss={loss.item():.4f}")


if __name__ == "__main__":
    test_pretrain_bin_dataset()
    test_sft_and_end_to_end()