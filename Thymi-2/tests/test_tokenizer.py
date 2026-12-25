import json
import os
import tempfile
from tokenizers import Tokenizer
from tokenizer.train_tokenizer import (
    SPECIAL_TOKENS,
    build_tokenizer,
    read_texts,
    save_and_test,
    train,
)


def test_tokenizer():
    samples = [
        "苔花如米小，也学牡丹开。Thymi-2 是新一代中文小模型。",
        "今天是2026年12月21日，计算 1234 + 5678 = 6912。",
        "def add(a, b):\n    return a + b  # 注意 x² != x2",
        "<|im_start|>assistant\n<think>\n先算个位 4+8=12\n</think>\n答案是 6912。<|im_end|>\n",
        "生僻字与表情测试：𠮷 𪚥 🚀🔥",
    ] * 5  # 重复几遍让常见词达到词频

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. 造一个临时 jsonl（故意夹坏 JSON、非 dict、text=None、空串测容错跳过）
        jsonl_path = os.path.join(tmpdir, "mini.jsonl")
        with open(jsonl_path, "w", encoding="utf-8") as f:
            f.write("{这不是合法json\n")
            f.write("[1, 2, 3]\n")
            f.write("null\n")
            f.write(json.dumps({"text": None}) + "\n")
            f.write(json.dumps({"text": ""}) + "\n")
            for s in samples:
                f.write(json.dumps({"text": s}, ensure_ascii=False) + "\n")

        # 验 read_texts 跳过坏行 + max_samples=0 空返回 + max_samples=3 精准截断
        assert list(read_texts(jsonl_path, max_samples=0)) == [], "max_samples=0 应返回空！"
        subset = list(read_texts(jsonl_path, max_samples=3))
        assert len(subset) == 3 and subset[0] == samples[0], "read_texts 容错或截断有误！"

        # 2. 验 save_and_test 先断言再原子存盘（断言失败时绝不写坏 tokenizer.json！）
        bad_dir = os.path.join(tmpdir, "bad_tok")
        untrained = build_tokenizer()
        try:
            save_and_test(untrained, bad_dir)
            raise AssertionError("未训练坏分词器不应通过 save_and_test！")
        except AssertionError:
            pass
        assert not os.path.exists(os.path.join(bad_dir, "tokenizer.json")), "校验失败不应落盘坏 tokenizer.json！"

        # 3. 训一个迷你 512 词表分词器并原子存盘
        tok = build_tokenizer()
        train(tok, read_texts(jsonl_path), vocab_size=512, min_frequency=2)
        save_and_test(tok, tmpdir)
        assert not os.path.exists(os.path.join(tmpdir, "tokenizer.json.tmp")), "原子保存残留 .tmp！"

        # 4. 重载存盘文件，验收 5 大核心契约
        reloaded = Tokenizer.from_file(os.path.join(tmpdir, "tokenizer.json"))

        # (a) 8 个 Special Token 的 ID 严格锁死为 0..7
        for idx, token in enumerate(SPECIAL_TOKENS):
            assert reloaded.token_to_id(token) == idx, f"{token} 的 ID 不是 {idx}！"

        # (b) <think> 和 </think> 绝不被 BPE 切碎（必须是单 token！）
        assert reloaded.encode("<think>").ids == [6], "<think> 被切碎了！"
        assert reloaded.encode("</think>").ids == [7], "</think> 被切碎了！"

        # (c) 单数字拆分（2026 绝不粘成一整块，保护数学计算）
        assert reloaded.encode("2026").tokens == ["2", "0", "2", "6"], "数字粘连了！"

        # (d) 全样本无损往返 + 0 个 <unk> + 词表装得进 uint16
        unk_id = reloaded.token_to_id("<unk>")
        assert reloaded.get_vocab_size() <= 65535
        for s in samples[:5]:
            ids = reloaded.encode(s).ids
            assert unk_id not in ids, f"出现 <unk>！文本: {s}"
            assert reloaded.decode(ids, skip_special_tokens=False) == s, f"未无损还原: {s}"

    print("✅ Thymi-2 现代 BPE 分词器全部 5 项硬核体检通过！")


if __name__ == "__main__":
    test_tokenizer()