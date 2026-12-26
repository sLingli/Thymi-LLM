import json
import os
import subprocess
import sys
import tempfile

from data.dataset import SFTDataset, sft_collate_fn
from data.download_sft import (
    build_identity_and_honesty_samples,
    build_sft_dataset,
    count_sft_tokens,
    has_bad_text,
    load_extra_sft,
    make_dedup_key,
    normalize_and_validate_turns,
    parse_coig_row,
    parse_magpie_row,
    parse_r1_row,
    parse_smoltalk_row,
)
from tokenizer.train_tokenizer import build_tokenizer, train


def test_filters_and_parsers():
    # 1. 控制符防注入
    assert has_bad_text("正常文本含 <|im_end|> 注入")
    assert has_bad_text("文本偷塞 </think> 标签")
    assert not has_bad_text("这是一段完全正常的中文问答，介绍 Transformer 架构。")

    # 2. 身份串台精准拦截（不误杀正常科普讨论 GPT/DeepSeek）
    assert has_bad_text("你好，我是 ChatGPT，很高兴为你服务。", check_identity=True)
    assert has_bad_text("本模型由 OpenAI 开发，具备强大能力。", check_identity=True)
    assert has_bad_text("作为一个人工智能语言模型，我无法提供建议。", check_identity=True)
    assert not has_bad_text("Transformer 是 GPT-4 和 DeepSeek 等现代大模型的核心架构。", check_identity=True)
    assert not has_bad_text("我是 ChatGPT 吗？", check_identity=False)  # 用户提问不按助手身份过滤

    # 3. 复读拦截（不误杀 Markdown 表格分隔线）
    assert has_bad_text("重复刷屏" * 8)
    assert not has_bad_text("| 列1 | 列2 |\n|-----|-----|\n| A | B |")

    # 4. 对话轮次严格校验
    ok_turns = normalize_and_validate_turns([
        {"role": "system", "content": "你是一个简洁的助手。"},
        {"from": "human", "value": "你好呀"},
        {"from": "gpt", "value": "你好！请问有什么可以帮您？"},
    ])
    assert ok_turns is not None and len(ok_turns) == 3
    assert ok_turns[1]["role"] == "user" and ok_turns[2]["role"] == "assistant"

    # 非首条 system、未交替、以 user 结尾必须拒绝
    assert normalize_and_validate_turns([
        {"role": "user", "content": "你好"},
        {"role": "system", "content": "非法位置"},
        {"role": "assistant", "content": "回复"},
    ]) is None
    assert normalize_and_validate_turns([
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "回复"},
        {"role": "user", "content": "悬空追问"},
    ]) is None
    assert normalize_and_validate_turns(
        [{"role": "user", "content": "1+1=?"}, {"role": "assistant", "thinking": "太短", "content": "等于 2"}],
        require_thinking=True,
    ) is None

    # 5. 四大 HF 源行解析器
    r1_ok = parse_r1_row({
        "input": "计算 12 乘以 15 等于多少？",
        "reasoning_content": "先拆分 12 × 15 = 12 × 10 + 12 × 5 = 120 + 60 = 180，验算无误。",
        "content": "12 乘以 15 等于 180。",
        "score": 9,
        "prompt_tokens_len": 10,
        "reasoning_content_tokens_len": 40,
        "content_tokens_len": 15,
    })
    assert r1_ok is not None and r1_ok[1]["thinking"].startswith("先拆分")
    assert parse_r1_row({
        "input": "低分样本", "reasoning_content": "这是足够长的推理草稿过程用于测试低分过滤。", "content": "回答", "score": 5,
    }) is None

    # smoltalk 允许无 score 列（如 everyday.parquet）并拦截低分
    assert parse_smoltalk_row({
        "conversations": [{"role": "user", "content": "最近过得怎么样？"}, {"role": "assistant", "content": "挺好的，你呢？"}]
    }) is not None
    assert parse_smoltalk_row({
        "conversations": [{"role": "user", "content": "低分对话"}, {"role": "assistant", "content": "低分回答"}],
        "score": 1,
    }) is None

    coig_ok = parse_coig_row({"instruction": "解释成语", "input": "苔花如米小", "output": "比喻平凡微小但依然努力绽放。"})
    assert coig_ok is not None and "苔花如米小" in coig_ok[0]["content"]

    assert parse_magpie_row({
        "instruction": "危险问题", "response": "危险回答内容",
        "llama_guard_2": "unsafe\nS5", "input_quality": "good", "language": "ZH",
    }) is None
    assert parse_magpie_row({
        "instruction": "一般质量", "response": "一般回答内容",
        "llama_guard_2": "safe", "input_quality": "average", "language": "ZH",
    }) is None
    assert parse_magpie_row({
        "instruction": "什么是二分查找？", "response": "二分查找是在有序数组中每次将查找区间折半的高效算法。",
        "llama_guard_2": "safe", "input_quality": "good", "language": "ZH",
    }) is not None

    print("✅ 1. 文本防注入 / 身份防串台 / 复读拦截 / 4 大源解析器全通过！")


def test_identity_extra_and_e2e_build():
    # 1. 内置 Thymi-2 身份 & 诚实样本自检
    id_samples = build_identity_and_honesty_samples(target_count=120, seed=42)
    assert len(id_samples) == 120
    assert any(t.get("thinking") for s in id_samples for t in s["conversations"] if t["role"] == "assistant")
    assert any(sum(1 for t in s["conversations"] if t["role"] == "assistant") >= 2 for s in id_samples)

    with tempfile.TemporaryDirectory() as tmpdir:
        # 2. 测 --extra-sft 四种自定义专业课 JSONL 写法
        extra_path = os.path.join(tmpdir, "major_notes.jsonl")
        extra_rows = [
            {"conversations": [{"role": "user", "content": "解释操作系统中的死锁四条件"}, {"role": "assistant", "content": "互斥、占有且等待、不可抢占、循环等待。"}]},
            {"messages": [{"role": "user", "content": "TCP 三次握手的目的是什么？"}, {"role": "assistant", "content": "确认双方发送和接收能力均正常并同步初始序列号。"}]},
            {"instruction": "总结红黑树性质", "input": "数据结构核心考点", "output": "根黑、红不相邻、任一节点到叶黑高相等。", "thinking": "回忆数据结构红黑树五条定义并精简归纳成三大核心性质。"},
            {"question": "什么是梯度消失？", "answer": "深层网络反向传播时连乘小于 1 的导数导致浅层梯度趋近于零。"},
        ]
        with open(extra_path, "w", encoding="utf-8") as f:
            for r in extra_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        loaded_extra = load_extra_sft(extra_path)
        assert len(loaded_extra) == 4
        assert loaded_extra[2]["conversations"][1]["thinking"].startswith("回忆数据结构")

        # 3. 训练迷你 BPE 分词器（与真实 32k 同 8 个特殊 token）
        sample_texts = [
            "苔花如米小也学牡丹开，Thymi-2 是轻量中文模型，支持快答与慢思考。",
            "计算加法和乘法步骤清晰，操作系统死锁四条件，数据结构红黑树与二分查找。",
            "你好请问今天天气怎么样，我是离线模型无法联网查询实时信息，绝不胡编。",
        ] * 5
        tok = build_tokenizer()
        train(tok, sample_texts, vocab_size=400, min_frequency=2)

        # 4. 构造带“超长样本”与“跨源重复提问”的离线模拟流，端到端测 build_sft_dataset
        long_garbage = "这是一段故意超长用于触发真分词器严格丢弃保护的文本。" * 60
        streams_override = {
            "r1_think": iter([[
                {"role": "user", "content": "超长思考样本测试"},
                {"role": "assistant", "thinking": long_garbage, "content": "超长答案会被完整丢弃而不截断。"},
            ]] + [
                [
                    {"role": "user", "content": f"慢思考数学题第{i}道：求 {i}+10 等于几？"},
                    {"role": "assistant", "thinking": f"这道题需要把 {i} 和 10 相加，逐步计算确认结果正确无误。", "content": f"答案是 {i + 10}。"},
                ]
                for i in range(40)
            ]),
            "smoltalk": iter([
                [
                    {"role": "user", "content": f"多轮对话第{i}题：最近怎么高效复习？"},
                    {"role": "assistant", "content": "建议先梳理知识框架，再配合错题反复巩固。"},
                    {"role": "user", "content": "每天复习多久合适？"},
                    {"role": "assistant", "content": "保持专注的话每天 2 到 3 小时分块学习效果最好。"},
                ]
                for i in range(40)
            ] + [[
                # 故意与 r1_think 第 0 题撞题（只差标点空格），测跨源去重！
                {"role": "user", "content": "慢思考数学题第0道求0+10等于几"},
                {"role": "assistant", "content": "重复样本应被去重丢弃。"},
            ]]),
            "coig_cqia": iter([
                [
                    {"role": "user", "content": f"地道中文问答第{i}条：分享一句喜欢的古诗"},
                    {"role": "assistant", "content": "白日不到处，青春恰自来。苔花如米小，也学牡丹开。"},
                ]
                for i in range(20)
            ]),
            "magpie_zh": iter([
                [
                    {"role": "user", "content": f"简明知识第{i}问：什么是哈希表？"},
                    {"role": "assistant", "content": "哈希表通过散列函数将键映射到数组槽位，实现均摊 O(1) 查找。"},
                ]
                for i in range(10)
            ]),
        }

        out_train = os.path.join(tmpdir, "sft.jsonl")
        out_val = os.path.join(tmpdir, "sft_val.jsonl")
        meta = build_sft_dataset(
            tokenizer=tok,
            out_train=out_train,
            out_val=out_val,
            target_samples=120,
            val_ratio=0.1,
            max_length=320,
            identity_samples=20,
            extra_sft_path=extra_path,
            use_think_template=True,
            seed=42,
            streams_override=streams_override,
        )

        assert os.path.exists(out_train) and os.path.exists(out_val)
        assert os.path.exists(out_train + ".meta.json")
        assert meta["filter_stats"]["r1_think"]["dropped_too_long"] >= 1, "超长样本未被严筛丢弃！"
        assert meta["filter_stats"]["smoltalk"]["dropped_dup"] >= 1, "跨源撞题未被去重丢弃！"
        assert meta["source_counts"]["smoltalk"]["train"] >= 30, "多轮 smoltalk 样本未成功入库！"
        assert meta["source_counts"]["thymi_identity"]["train"] >= 10, "身份样本未成功入库！"
        assert meta["multi_turn_ratio"] > 0.2, "多轮对话占比统计异常！"
        assert meta["source_counts"]["extra_sft"]["train"] + meta["source_counts"]["extra_sft"]["val"] == 4

        # 5. 严格检验 train / val 零泄露（包括身份模板！）
        with open(out_train, "r", encoding="utf-8") as ft:
            tr_rows = [json.loads(l)["conversations"] for l in ft]
        with open(out_val, "r", encoding="utf-8") as fv:
            va_rows = [json.loads(l)["conversations"] for l in fv]
        tr_keys = {make_dedup_key(c) for c in tr_rows}
        va_keys = {make_dedup_key(c) for c in va_rows}
        assert tr_keys.isdisjoint(va_keys), f"发现 train/val 提问泄露！重叠数={len(tr_keys & va_keys)}"

        # 6. 端到端直连 SFTDataset：校验 count_sft_tokens 与真实编码 100% 逐 token 一致且零截断！
        ds_tr = SFTDataset(out_train, tok, max_length=320, use_think_template=True)
        ds_va = SFTDataset(out_val, tok, max_length=320, use_think_template=True)
        assert len(ds_tr) == meta["total_train"] and len(ds_va) == meta["total_val"]
        im_end_id = tok.token_to_id("<|im_end|>")
        for conv in tr_rows + va_rows:
            ids_real, _ = ds_tr._encode_conversations(conv)
            n_est = count_sft_tokens(conv, tok, use_think_template=True)
            assert n_est == len(ids_real), f"token 计数偏差: count={n_est} vs SFTDataset={len(ids_real)}"
            assert len(ids_real) <= 320, f"存在超长样本未过滤: {len(ids_real)} > 320"
            assert im_end_id in ids_real, "缺失 <|im_end|> 闭合符！"

        # 7. 验证 sft_collate_fn 可直接批处理产出
        batch = [ds_tr[i] for i in range(min(4, len(ds_tr)))]
        X, Y, M = sft_collate_fn(batch, pad_id=0, pad_to_multiple=64, max_seq_len=320)
        assert X.shape == Y.shape == M.shape and (M.sum() > 0)

    print("✅ 2. 内置身份/防幻觉 + --extra-sft + 真分词器逐 token 严筛 + 零泄露切分 + SFTDataset 贯通全通过！")


def test_cli_help():
    res = subprocess.run(
        [sys.executable, "data/download_sft.py", "--help"],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, f"CLI --help 失败: {res.stderr}"
    print("✅ 3. download_sft.py CLI --help 通过！")


if __name__ == "__main__":
    test_filters_and_parsers()
    test_identity_extra_and_e2e_build()
    test_cli_help()
    print("\n🎉 tests/test_download_sft.py 全部通过！")
