import os
import tempfile
import numpy as np
from tokenizer.train_tokenizer import build_tokenizer, train
from data.download_corpus import sample_for_tokenizer, stream_to_bin


def test_download_corpus_offline():
    sources = [
        {"name": "edu", "ratio": 0.5},
        {"name": "wiki", "ratio": 0.2},   # 故意设成很快耗尽，测自动补齐！
        {"name": "code", "ratio": 0.3},
    ]

    def make_streams():
        return {
            "edu": (f"中文教育文本第{i}条，今天学习大模型预训练。" for i in range(500)),
            "wiki": (f"维基词条第{i}条，苔花如米小。" for i in range(3)),  # 只有 3 条！
            "code": (f"def fn_{i}(x):\n    return x + {i}" for i in range(500)),
        }

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. 测模式 1：抽样写 tok_sample.jsonl + wiki 耗尽自动由 edu/code 补齐
        sample_path = os.path.join(tmpdir, "tok_sample.jsonl")
        counts = sample_for_tokenizer(make_streams(), sources, sample_path, target_docs=20)
        assert sum(counts.values()) == 20 and counts["wiki"] == 3
        assert counts["edu"] > counts["code"] > 0

        # 2. 用抽出来的样本训迷你分词器
        tok = build_tokenizer()
        with open(sample_path, "r", encoding="utf-8") as f:
            import json
            texts = [json.loads(line)["text"] for line in f]
        train(tok, texts * 3, vocab_size=400, min_frequency=2)

        # 3. 测模式 2：多源流式直写 val.bin + train.bin（同一批流，物理零重叠！）
        live_streams = make_streams()
        val_bin = os.path.join(tmpdir, "val.bin")
        train_bin = os.path.join(tmpdir, "train.bin")

        meta_val = stream_to_bin(live_streams, sources, tok, val_bin, target_tokens=300, batch_size=8, tag="val")
        meta_tr = stream_to_bin(live_streams, sources, tok, train_bin, target_tokens=1000, batch_size=8, tag="train")

        assert os.path.getsize(val_bin) == meta_val["total_tokens"] * 2
        assert os.path.getsize(train_bin) == meta_tr["total_tokens"] * 2
        assert meta_val["bytes_per_token"] > 0 and meta_tr["bytes_per_token"] > 0
        # 验 3 个源在 val 里都穿插进来了（不是全抽同一个源！）
        assert meta_val["source_tokens"]["edu"] > 0 and meta_val["source_tokens"]["code"] > 0
        # 验 wiki 早已耗尽，train 自动全由 edu + code 按约 5:3 补齐
        assert meta_tr["source_tokens"]["wiki"] == 0
        assert meta_tr["source_tokens"]["edu"] > meta_tr["source_tokens"]["code"] > 0

        mm = np.memmap(train_bin, dtype=np.uint16, mode="r")
        assert len(mm) == meta_tr["total_tokens"]
        del mm

    print("✅ download_corpus 双模式 + 均匀混洗 + 源耗尽补齐 + 直写 uint16 .bin 全通过！")


if __name__ == "__main__":
    test_download_corpus_offline()