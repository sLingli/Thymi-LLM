import os
import json
import argparse
import numpy as np

from tokenizers import Tokenizer

def encode_jsonl_to_bin(input_path, output_path, tokenizer_path, batch_size=2048) -> dict:

    tokenizer = Tokenizer.from_file(tokenizer_path)
    assert tokenizer.get_vocab_size() <= 65535, "词表超出 uint16 上限！"
    eos_id = tokenizer.token_to_id("<|eos|>")
    assert eos_id is not None

    # 预训练正文禁用 Special Token 字面量匹配，防止正文里的 <|eos|>/<|im_start|>/<think> 伪造文档边界
    if hasattr(tokenizer, "encode_special_tokens"):
        tokenizer.encode_special_tokens = True

    total_docs = 0
    total_tokens = 0
    total_utf8_bytes = 0

    def flush(batch_texts, out_f):
        nonlocal total_docs, total_tokens, total_utf8_bytes
        encodings = tokenizer.encode_batch(batch_texts)
        ids = []
        for text, enc in zip(batch_texts, encodings):
            if not enc.ids:
                continue
            ids.extend(enc.ids)
            ids.append(eos_id)
            total_docs += 1
            total_utf8_bytes += len(text.encode("utf-8"))
        if ids:
            arr = np.array(ids, dtype=np.uint16)
            arr.tofile(out_f)
            total_tokens += len(ids)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    meta_path = output_path + ".meta.json"
    tmp_bin = output_path + ".tmp"
    tmp_meta = meta_path + ".tmp"
    if os.path.exists(meta_path):
        os.remove(meta_path)

    batch_texts = []

    try:
        with open(input_path, "r", encoding="utf-8") as in_f, open(tmp_bin, "wb") as out_f:
            for line in in_f:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                text = obj.get("text")
                if not isinstance(text, str) or not text:
                    continue
                batch_texts.append(text)
                if len(batch_texts) >= batch_size:
                    flush(batch_texts, out_f)
                    batch_texts.clear()

            # 循环结束后，把最后凑不满一整批的“尾巴”也刷进磁盘
            if batch_texts:
                flush(batch_texts, out_f)
                batch_texts.clear()

        meta = {
            "input_path": input_path,
            "output_path": output_path,
            "dtype": "uint16",
            "vocab_size": tokenizer.get_vocab_size(),
            "eos_id": eos_id,
            "total_docs": total_docs,
            "total_tokens": total_tokens,
            "total_utf8_bytes": total_utf8_bytes,
            "bytes_per_token": (total_utf8_bytes / total_tokens) if total_tokens > 0 else 0.0,
        }
        with open(tmp_meta, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, ensure_ascii=False, indent=2)

        os.replace(tmp_bin, output_path)
        os.replace(tmp_meta, meta_path)
    except Exception:
        for p in (tmp_bin, tmp_meta):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
        raise

    return meta


def main():
    parser = argparse.ArgumentParser(description="将 JSONL 语料流式编码为 uint16 .bin 二进制流")
    parser.add_argument("--input", type=str, default="data/processed/pretrain.jsonl")
    parser.add_argument("--output", type=str, default="data/processed/pretrain.bin")
    parser.add_argument("--tokenizer", type=str, default="tokenizer/tokenizer.json")
    parser.add_argument("--batch-size", type=int, default=2048)
    args = parser.parse_args()

    meta = encode_jsonl_to_bin(
        input_path=args.input,
        output_path=args.output,
        tokenizer_path=args.tokenizer,
        batch_size=args.batch_size,
    )
    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(
        f"✅ 打包完成: {args.output} ({size_mb:.2f} MB) | "
        f"文档={meta['total_docs']:,} | Tokens={meta['total_tokens']:,} | "
        f"bytes/tok={meta['bytes_per_token']:.3f}"
    )


if __name__ == "__main__":
    main()