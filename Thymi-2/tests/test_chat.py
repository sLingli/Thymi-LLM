from dataclasses import asdict
import json
import os
import subprocess
import sys
import tempfile

import torch

from config.thymi_config import ModelConfig
from model.thymi import ThymiModel
from tokenizer.train_tokenizer import build_tokenizer, train
from tools.chat import (
    EVAL_SUITE,
    build_chat_prompt,
    generate_reply,
    load_thymi_checkpoint,
    run_eval_suite,
    split_thinking_ids,
    stream_reply,
    trim_history_to_budget,
)


def _make_mini_tokenizer():
    texts = [
        "你好我是Thymi-2，苔花如米小也学牡丹开，支持快答与慢思考推理。",
        "计算数学题步骤清晰，历史朝代唐宋元明清，草莓苹果香蕉。",
    ] * 6
    tok = build_tokenizer()
    train(tok, texts, vocab_size=320, min_frequency=2)
    return tok


def test_prompt_trim_and_split():
    tok = _make_mini_tokenizer()
    im_end_id = tok.token_to_id("<|im_end|>")
    think_end_id = tok.token_to_id("</think>")

    # 1. 快答 / 慢思考 / 多轮提示词精确对齐 SFTDataset
    hist = [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好呀"},
        {"role": "user", "content": "1+1等于几"},
    ]
    p_think = build_chat_prompt(hist, mode="think", system_prompt="简洁助手")
    assert p_think.startswith("<|im_start|>system\n简洁助手<|im_end|>\n")
    assert "<|im_start|>assistant\n<think>\n\n</think>\n你好呀<|im_end|>\n" in p_think
    assert p_think.endswith("<|im_start|>assistant\n<think>\n")

    p_fast = build_chat_prompt(hist, mode="fast")
    assert p_fast.endswith("<|im_start|>assistant\n<think>\n\n</think>\n")

    # 2. 超窗平滑裁剪（保留最新用户提问，不崩溃）
    long_hist = []
    for i in range(15):
        long_hist.append({"role": "user", "content": f"第{i}轮提问：介绍一下苔花如米小"})
        long_hist.append({"role": "assistant", "content": f"第{i}轮回答：这是第{i}段回复内容。"})
    long_hist.append({"role": "user", "content": "最新一问"})
    trimmed, ids = trim_history_to_budget(long_hist, tok, max_seq_len=96, reserve_new_tokens=32, mode="think")
    assert trimmed[-1]["content"] == "最新一问"
    assert len(ids) <= 64

    # 3. Token ID 精确拆分思考区与答案区
    think_part = tok.encode("先算一步").ids
    ans_part = tok.encode("答案是2").ids
    seq = think_part + [think_end_id] + ans_part + [im_end_id, 99]
    parsed = split_thinking_ids(seq, tok, mode="think", eos_id=im_end_id, think_end_id=think_end_id)
    assert parsed["think_closed"] and parsed["stopped_by_eos"]
    assert parsed["think_tokens"] == len(think_part) and parsed["answer_tokens"] == len(ans_part)
    assert "先算" in parsed["thinking"] and "2" in parsed["answer"]

    # 未闭合 </think> 时应标 think_closed=False
    unclosed = split_thinking_ids(think_part, tok, mode="think", eos_id=im_end_id, think_end_id=think_end_id)
    assert (not unclosed["think_closed"]) and (not unclosed["stopped_by_eos"])

    print("✅ 1. 双模提示模板 / 超窗多轮裁剪 / Token ID 思考拆分全通过！")


def test_checkpoint_stream_and_eval_suite():
    torch.manual_seed(0)
    tok = _make_mini_tokenizer()
    vocab_size = tok.get_vocab_size()
    # vocab_size 须为 64 倍数，320 刚好满足！
    cfg = ModelConfig(
        dim=64, n_layers=2, n_heads=4, n_kv_heads=2,
        vocab_size=vocab_size, max_seq_len=128, checkpoint_stride=0,
    )
    model = ThymiModel(cfg)

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. 测试真断点格式（含 model_cfg 与 _orig_mod. 前缀剥离）加载
        ckpt_path = os.path.join(tmpdir, "sft_last.pt")
        wrapped_state = {f"_orig_mod.{k}": v for k, v in model.state_dict().items()}
        torch.save({"model": wrapped_state, "model_cfg": asdict(cfg), "step": 10}, ckpt_path)

        loaded, loaded_cfg = load_thymi_checkpoint(ckpt_path, device="cpu")
        assert loaded_cfg.dim == 64 and loaded_cfg.n_layers == 2

        # 2. 对比非流式 generate_reply 与流式 stream_reply 在贪心模式（temp=0）下逐词完全一致 + 硬刹车生效！
        hist = [{"role": "user", "content": "你好"}]
        res_batch = generate_reply(
            loaded, tok, hist, mode="think", max_new_tokens=10,
            max_think_tokens=4, temperature=0.0, repetition_penalty=1.0, device="cpu",
        )
        res_stream = stream_reply(
            loaded, tok, hist, mode="think", max_new_tokens=10,
            max_think_tokens=4, temperature=0.0, repetition_penalty=1.0, device="cpu", use_color=False,
        )
        assert res_batch["think_closed"] and res_stream["think_closed"], "思考预算硬刹车未生效！"
        assert res_batch["thinking"] == res_stream["thinking"]
        assert res_batch["answer"] == res_stream["answer"]
        assert res_batch["think_tokens"] <= 4

        # 3. 测固定统一考卷（抽 2 题单轮 + 多轮，校验 JSON & Markdown 成绩单生成）
        assert len(EVAL_SUITE) == 25
        mini_suite = [EVAL_SUITE[0], EVAL_SUITE[3], EVAL_SUITE[-1]]
        out_prefix = os.path.join(tmpdir, "eval_mini")
        summary = run_eval_suite(
            loaded, tok, out_prefix=out_prefix, device="cpu",
            max_new_tokens=12, max_think_tokens=5, temperature=0.0,
            suite=mini_suite, ckpt_label=ckpt_path,
        )
        assert summary["total_items"] == 3 and summary["total_turns"] == 4
        assert os.path.exists(out_prefix + ".json") and os.path.exists(out_prefix + ".md")
        with open(out_prefix + ".json", "r", encoding="utf-8") as f:
            loaded_json = json.load(f)
        assert len(loaded_json["results"]) == 3

    print("✅ 2. 断点加载 / 贪心流式与非流式逐字一致 / 硬刹车 / 25 题考卷与成绩单全通过！")


def test_cli_help():
    res = subprocess.run(
        [sys.executable, "-m", "tools.chat", "--help"],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, f"CLI --help 失败: {res.stderr}"
    print("✅ 3. tools.chat CLI --help 通过！")


if __name__ == "__main__":
    test_prompt_trim_and_split()
    test_checkpoint_stream_and_eval_suite()
    test_cli_help()
    print("\n🎉 tests/test_chat.py 全部通过！")
