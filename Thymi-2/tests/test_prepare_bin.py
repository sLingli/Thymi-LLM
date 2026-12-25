import json
import os
import tempfile
import numpy as np
from tokenizers import Tokenizer
from tokenizer.train_tokenizer import build_tokenizer, train
from data.prepare_bin import encode_jsonl_to_bin


def test_prepare_bin():
    docs = [
        "苔花如米小，也学牡丹开。",
        "今天是2026年12月21日，计算 123 + 456 = 579。",
        "def square(x):\n    return x * x  # x²",
        "<|im_start|>assistant\n<think>\n一步步推\n</think>\n好了。<|im_end|>",
        "正文里字面出现 <|eos|> 绝不能把一篇文档切成两半！",
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. 先在临时目录训一个迷你分词器
        tok_path = os.path.join(tmpdir, "tokenizer.json")
        tok = build_tokenizer()
        train(tok, docs * 3, vocab_size=400, min_frequency=2)
        tok.save(tok_path)

        # 2. 造测试 JSONL（故意夹杂坏 JSON、非 dict、空字符串、None）
        jsonl_path = os.path.join(tmpdir, "raw.jsonl")
        with open(jsonl_path, "w", encoding="utf-8") as f:
            f.write("{坏掉的一行\n")
            f.write("[1, 2, 3]\n")
            f.write("null\n")
            f.write('"plain_string"\n')
            f.write(json.dumps({"text": ""}) + "\n")
            f.write(json.dumps({"text": None}) + "\n")
            for d in docs:
                f.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")

        # 3. 故意设 batch_size=2（5 条 = 2 + 2 + 尾巴 1），打包成 uint16 .bin
        bin_path = os.path.join(tmpdir, "out", "train.bin")
        meta = encode_jsonl_to_bin(jsonl_path, bin_path, tok_path, batch_size=2)

        # 验统计数 + 精确文件字节数（uint16 = 2 字节/token）+ 原子落盘无 .tmp 残留
        assert meta["total_docs"] == len(docs), f"文档数不对: {meta['total_docs']}"
        assert os.path.getsize(bin_path) == meta["total_tokens"] * 2, "文件字节数不是 tokens*2！"
        assert os.path.exists(bin_path + ".meta.json"), "旁文件 .meta.json 没生成！"
        assert not os.path.exists(bin_path + ".tmp") and not os.path.exists(bin_path + ".meta.json.tmp")
        assert meta["bytes_per_token"] > 0

        # 4. 用 np.memmap 零拷贝直读，按 <|eos|> 切回 5 篇原文逐字比对（正文里的 <|eos|> 未伪造边界！）
        mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
        all_ids = mm.tolist()
        del mm  # ⚠️ Windows 小技巧：退出临时目录前先释放 memmap 文件句柄，防 WinError 32

        eos_id = tok.token_to_id("<|eos|>")
        im_start_id = tok.token_to_id("<|im_start|>")
        assert im_start_id not in all_ids, "正文里的字面 <|im_start|> 不应被编码为 Special Token！"
        reconstructed = []
        cur = []
        for tid in all_ids:
            if tid == eos_id:
                reconstructed.append(tok.decode(cur, skip_special_tokens=False))
                cur = []
            else:
                cur.append(tid)

        assert cur == [], "末尾缺少 <|eos|> 封口！"
        assert reconstructed == docs, f"还原内容不一致！\n{reconstructed}\nvs\n{docs}"

    print(
        f"✅ prepare_bin 全部 4 项硬核体检通过！"
        f"(docs={meta['total_docs']}, tokens={meta['total_tokens']}, "
        f"bytes/tok={meta['bytes_per_token']:.2f})"
    )


if __name__ == "__main__":
    test_prepare_bin()