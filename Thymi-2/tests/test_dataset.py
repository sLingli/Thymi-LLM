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

        # 验越界/负数索引抛 IndexError（直接迭代可正常停止，不死循环）
        for bad_idx in (-1, len(ds), len(ds) + 5):
            try:
                _ = ds[bad_idx]
                raise AssertionError(f"PretrainBinDataset[{bad_idx}] 应抛 IndexError！")
            except IndexError:
                pass
        assert len(list(ds)) == 3

        # 验 PID fork 检测重开 memmap + __getstate__ 剥离句柄 + close() 显式关闭底层 mmap
        mm_before = ds._mm
        ds._pid = -1
        mm_after = ds._get_memmap()
        assert mm_after is not mm_before and ds._pid == os.getpid()
        state = ds.__getstate__()
        assert state["_mm"] is None and state["_pid"] is None
        raw_mmap = ds._mm._mmap
        ds.close()
        assert ds._mm is None and ds._pid is None and raw_mmap.closed

        # 验奇数字节损坏文件在 __init__ 立即报 ValueError
        odd_path = os.path.join(tmpdir, "odd.bin")
        with open(odd_path, "wb") as f:
            f.write(b"\x00" * 21)
        try:
            PretrainBinDataset(odd_path, seq_len=8)
            raise AssertionError("奇数字节 .bin 应报 ValueError！")
        except ValueError:
            pass

    print("✅ 1. PretrainBinDataset 零 Padding 无缝切块 + 越界/PID/奇数文件防护通过！")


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
        # 1. 训迷你分词器（vocab <= 512，刻意含 \n\n 以测跨边界 BPE 合并对齐）
        corpus = [
            "你是 Thymi-2 助手。算一下 12+34 先算个位 2+4=6 等于 46。\n\n答案在这里",
            "刚才你用了 <|im_start|>assistant 吗？再说你好 你好！一句话介绍春天 春风吹绿了大地。标签用法",
        ] * 10
        tok = build_tokenizer()
        train(tok, corpus, vocab_size=512, min_frequency=2)

        # 故意混入空行与纯空白行，测 SFTDataset 自动跳过 + 弹出 EOF 哨兵
        sft_path = os.path.join(tmpdir, "sft.jsonl")
        with open(sft_path, "w", encoding="utf-8") as f:
            f.write("\n")
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.write("   \n")

        ds = SFTDataset(sft_path, tok, max_length=128, use_think_template=True)
        assert len(ds) == 2, f"空行未跳过: len={len(ds)}"

        # 验 ds[-1] 正常返回末条、ds[len(ds)] 抛 IndexError、for x in ds 正常结束
        last_x, last_y, last_m = ds[-1]
        ref_x, ref_y, ref_m = ds[1]
        assert torch.equal(last_x, ref_x) and torch.equal(last_y, ref_y) and torch.equal(last_m, ref_m)
        try:
            _ = ds[len(ds)]
            raise AssertionError("ds[len(ds)] 应抛 IndexError！")
        except IndexError:
            pass
        assert len(list(ds)) == 2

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

        # 2b. 验正文句中提及 <think> 时绝不静默丢弃 thinking 字段，且 content=None 不崩溃
        mid_think_conv = [
            {"role": "user", "content": "标签用法"},
            {"role": "assistant", "thinking": "解释一下", "content": "你可以用 <think> 标签。"},
            {"role": "user", "content": None},
            {"role": "assistant", "content": None},
        ]
        mt_ids, mt_mask = ds._encode_conversations(mid_think_conv)
        mt_learned = tok.decode([t for t, mv in zip(mt_ids, mt_mask) if mv == 1], skip_special_tokens=False)
        assert "解释一下" in mt_learned and "你可以用 <think> 标签。" in mt_learned

        # 2c. 验 use_think_template=False 且 content 以 \n 开头时，与整段推理分词 100% 一致
        ds_nothink = SFTDataset(sft_path, tok, max_length=128, use_think_template=False)
        nl_conv = [
            {"role": "user", "content": "测试"},
            {"role": "assistant", "content": "\n答案在这里"},
        ]
        enc_ids, enc_mask = ds_nothink._encode_conversations(nl_conv)
        expected_ids = tok.encode(
            "<|im_start|>user\n测试<|im_end|>\n<|im_start|>assistant\n\n答案在这里<|im_end|>\n"
        ).ids
        assert enc_ids == expected_ids, f"前导 \\n BPE 边界错位：{enc_ids} vs {expected_ids}"
        assert sum(enc_mask) > 0
        print("✅ 2. SFTDataset 多轮/空行/EOF哨兵/句中<think>/前导\\n边界 100% 精准！")

        # 3. 验 sft_collate_fn 64 倍数对齐 + max_seq_len 上限防护（非 64 倍数 100 绝不越界！）
        loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=sft_collate_fn)
        bx, by, bm = next(iter(loader))
        assert bx.shape[0] == 2 and bx.shape[1] % 64 == 0, f"未对齐 64 倍数: {bx.shape}"
        short_len = ds[1][0].size(0)
        assert (bx[1, short_len:] == 0).all() and (bm[1, short_len:] == 0).all()

        long_path = os.path.join(tmpdir, "sft_long.jsonl")
        with open(long_path, "w", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "conversations": [
                            {"role": "user", "content": "一句话介绍春天 " * 30},
                            {"role": "assistant", "content": "春风吹绿了大地。" * 30},
                        ]
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        ds_100 = SFTDataset(long_path, tok, max_length=100, use_think_template=True)
        lx, ly, lm = ds_100[0]
        assert lx.size(0) == 100, f"X 应吃满 max_length=100，实际={lx.size(0)}"
        cbx, cby, cbm = sft_collate_fn([(lx, ly, lm)], pad_id=0, pad_to_multiple=64, max_seq_len=100)
        assert cbx.shape == (1, 100), f"max_seq_len=100 封顶失败: {cbx.shape}"
        # 验空对话批不产出 0 长度张量
        empty_x = torch.empty(0, dtype=torch.long)
        empty_m = torch.empty(0, dtype=torch.float)
        ebx, _, ebm = sft_collate_fn([(empty_x, empty_x, empty_m)], pad_id=0, pad_to_multiple=64, max_seq_len=100)
        assert ebx.shape[1] >= 1 and ebm.sum().item() == 0.0
        print(f"✅ 3. sft_collate_fn 64 倍数对齐 + max_seq_len 封顶通过！批形状={tuple(bx.shape)} / {tuple(cbx.shape)}")

        # 4. 端到端贯通 ThymiModel：含常规 64 倍数批与非 64 倍数 max_seq_len=100 批！
        cfg = ModelConfig(
            dim=128, n_layers=2, n_heads=4, n_kv_heads=2,
            vocab_size=512, max_seq_len=256,
        )
        model = ThymiModel(cfg)
        _, loss, _ = model(bx, targets=by, loss_mask=bm)
        loss.backward()
        assert torch.isfinite(loss), "端到端 Loss 异常！"

        cfg_100 = ModelConfig(
            dim=128, n_layers=1, n_heads=4, n_kv_heads=2,
            vocab_size=512, max_seq_len=100,
        )
        model_100 = ThymiModel(cfg_100)
        _, loss_100, _ = model_100(cbx, targets=cby, loss_mask=cbm)
        loss_100.backward()
        assert torch.isfinite(loss_100), "非 64 倍数 max_seq_len=100 端到端 Loss 异常！"
        print(f"✅ 4. 全链路端到端（Tokenizer → SFTDataset → ThymiModel）贯通！loss={loss.item():.4f}")


if __name__ == "__main__":
    test_pretrain_bin_dataset()
    test_sft_and_end_to_end()