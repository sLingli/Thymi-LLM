import argparse
import json
import os
import time
import numpy as np

# 5 源黄金多元配方（全部 100% 公开免授权、支持 Parquet 流式直读，主字段均为 "text"）
SOURCES = [
    {
        "name": "edu_zh",
        "repo": "opencsg/Fineweb-Edu-Chinese-V2.1",
        "config": None,
        "kwargs": {"data_dir": "4_5"},
        "ratio": 0.35,
    },
    {
        "name": "cosmopedia_zh",
        "repo": "opencsg/chinese-cosmopedia",
        "config": None,
        "kwargs": {},
        "ratio": 0.30,
    },
    {
        "name": "wiki_zh",
        "repo": "wikimedia/wikipedia",
        "config": "20231101.zh",
        "kwargs": {},
        "ratio": 0.05,
    },
    {
        "name": "code",
        "repo": "OpenCoder-LLM/opc-fineweb-code-corpus",
        "config": None,
        "kwargs": {},
        "ratio": 0.15,
    },
    {
        "name": "math",
        "repo": "HuggingFaceTB/finemath",
        "config": "finemath-4plus",
        "kwargs": {},
        "ratio": 0.15,
    },
]


def clean_doc(text: str, min_chars: int = 80, max_chars: int = 50000) -> str | None:
    """保留完整长文（绝不切 650 字碎片！），只清理过短残片与极端超大垃圾日志"""
    if not isinstance(text, str):
        return None
    text = text.replace("\r\n", "\n").strip()
    if len(text) < min_chars:
        return None
    if len(text) > max_chars:
        text = text[:max_chars]
    return text


def open_hf_stream(src: dict, min_chars: int = 80):
    """打开单个 HF Parquet 流，遇到单条异常自动跳过"""
    from datasets import load_dataset

    if src["config"] is not None:
        ds = load_dataset(src["repo"], src["config"], split="train", streaming=True, **src["kwargs"])
    else:
        ds = load_dataset(src["repo"], split="train", streaming=True, **src["kwargs"])

    for item in ds:
        doc = clean_doc(item.get("text", ""), min_chars=min_chars)
        if doc is not None:
            yield doc


def sample_for_tokenizer(
    streams: dict,
    sources: list,
    out_jsonl: str,
    target_docs: int = 300_000,
) -> dict:
    """模式 1：按 5 源黄金比例抽取混合文本样本，专供训练 32k BPE 分词器"""
    os.makedirs(os.path.dirname(out_jsonl) or ".", exist_ok=True)
    active = list(sources)
    counts = {s["name"]: 0 for s in sources}
    total = 0
    t0 = time.time()

    with open(out_jsonl, "w", encoding="utf-8") as f:
        while total < target_docs and active:
            # 最小完成比调度：谁的“已抽条数 / 目标占比”最低，下一条就抽谁！
            src = min(active, key=lambda s: counts[s["name"]] / s["ratio"])
            name = src["name"]
            try:
                doc = next(streams[name])
            except Exception as e:
                print(f"\n[提示] 数据源 {name} 提前结束 ({type(e).__name__})，剩余配额由其余源按比例补齐。")
                active.remove(src)
                continue

            f.write(json.dumps({"text": doc}, ensure_ascii=False) + "\n")
            counts[name] += 1
            total += 1
            if total % 50_000 == 0:
                print(f"  [分词样本] {total:,}/{target_docs:,} 条 | 耗时 {time.time()-t0:.1f}s | {counts}", flush=True)

    print(f"✅ 分词器混合样本就绪：{out_jsonl} ({total:,} 条, {counts})")
    return counts


def stream_to_bin(
    streams: dict,
    sources: list,
    tokenizer,
    out_path: str,
    target_tokens: int,
    batch_size: int = 512,
    tag: str = "train",
) -> dict:
    """模式 2 核心：从多源流直接批量编码并流式写入 uint16 .bin + .meta.json（零中间大文件！）"""
    assert tokenizer.get_vocab_size() <= 65535, "词表超出 uint16 上限！"
    eos_id = tokenizer.token_to_id("<|eos|>")
    assert eos_id is not None, "分词器缺少 <|eos|>！"

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    active = list(sources)
    src_tokens = {s["name"]: 0 for s in sources}
    est_tokens = {s["name"]: 0 for s in sources}
    total_docs = 0
    total_tokens = 0
    total_utf8_bytes = 0
    t0 = time.time()
    report_step = max(1_000_000, target_tokens // 50)
    next_report = report_step

    def flush(batch_pairs, out_f):
        nonlocal total_docs, total_tokens, total_utf8_bytes
        texts = [t for _, t in batch_pairs]
        names = [n for n, _ in batch_pairs]
        encs = tokenizer.encode_batch(texts)
        ids = []
        for name, text, enc in zip(names, texts, encs):
            if not enc.ids:
                continue
            n_tok = len(enc.ids) + 1
            ids.extend(enc.ids)
            ids.append(eos_id)
            src_tokens[name] += n_tok
            total_docs += 1
            total_tokens += n_tok
            total_utf8_bytes += len(text.encode("utf-8"))
            if total_tokens >= target_tokens:
                break
        if ids:
            np.array(ids, dtype=np.uint16).tofile(out_f)

    pending = []
    with open(out_path, "wb") as out_f:
        while total_tokens < target_tokens and active:
            src = min(active, key=lambda s: est_tokens[s["name"]] / s["ratio"])
            name = src["name"]
            try:
                doc = next(streams[name])
            except Exception as e:
                print(f"\n[提示] 数据源 {name} 已耗尽或中断 ({type(e).__name__})，剩余配额由其余源按比例补齐。")
                active.remove(src)
                continue

            pending.append((name, doc))
            est_tokens[name] += max(1, len(doc) // 2) 
            if len(pending) >= batch_size:
                flush(pending, out_f)
                pending.clear()
                est_tokens.update(src_tokens)
                if total_tokens >= next_report:
                    dt = max(1e-3, time.time() - t0)
                    speed = total_tokens / dt
                    eta_m = max(0.0, (target_tokens - total_tokens) / speed / 60.0)
                    pct = min(100.0, total_tokens / target_tokens * 100.0)
                    mix = " ".join(f"{k}:{v/1e6:.0f}M" for k, v in src_tokens.items())
                    print(
                        f"  [{tag} {pct:5.1f}%] {total_tokens/1e6:>7.1f}M/{target_tokens/1e6:.0f}M tok | "
                        f"{speed/1e3:>6.1f}k tok/s | ETA {eta_m:.1f}m | {mix}",
                        flush=True,
                    )
                    next_report += report_step

        if pending and total_tokens < target_tokens:
            flush(pending, out_f)
            pending.clear()

    meta = {
        "output_path": out_path,
        "dtype": "uint16",
        "vocab_size": tokenizer.get_vocab_size(),
        "eos_id": eos_id,
        "total_docs": total_docs,
        "total_tokens": total_tokens,
        "total_utf8_bytes": total_utf8_bytes,
        "bytes_per_token": (total_utf8_bytes / total_tokens) if total_tokens > 0 else 0.0,
        "source_tokens": src_tokens,
    }
    with open(out_path + ".meta.json", "w", encoding="utf-8") as mf:
        json.dump(meta, mf, ensure_ascii=False, indent=2)

    size_gb = os.path.getsize(out_path) / (1024 ** 3)
    print(
        f"✅ [{tag}] 打包完成: {out_path} ({size_gb:.2f} GB) | "
        f"docs={total_docs:,} | tokens={total_tokens:,} | bytes/tok={meta['bytes_per_token']:.3f}"
    )
    return meta


def parse_args():
    parser = argparse.ArgumentParser(description="Thymi-2 五源多元预训练语料流式构建工具")
    parser.add_argument("--mode", type=str, required=True, choices=["tokenizer-sample", "pretrain-bin"])
    parser.add_argument("--sample-out", type=str, default="data/processed/tok_sample.jsonl")
    parser.add_argument("--sample-docs", type=int, default=300_000)
    parser.add_argument("--tokenizer", type=str, default="tokenizer/tokenizer.json")
    parser.add_argument("--out-train", type=str, default="data/processed/pretrain.bin")
    parser.add_argument("--out-val", type=str, default="data/processed/val.bin")
    parser.add_argument("--target-tokens", type=int, default=10_000_000_000, help="默认 10B Tokens！")
    parser.add_argument("--val-tokens", type=int, default=4_096_000, help="独立验证集 ~4.1M tok (2000 块 × 2048)")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hf-mirror", action="store_true", help="国内本地调试可用；Colab 海外机房请勿开！")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.hf_mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    streams = {s["name"]: open_hf_stream(s) for s in SOURCES}

    if args.mode == "tokenizer-sample":
        sample_for_tokenizer(streams, SOURCES, args.sample_out, target_docs=args.sample_docs)
    else:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(args.tokenizer)
        # 先从同一批流的头部物理切出独立验证集，再继续往后拉 10B 训练集（保证零重叠！）
        stream_to_bin(streams, SOURCES, tokenizer, args.out_val, args.val_tokens, batch_size=args.batch_size, tag="val")
        stream_to_bin(streams, SOURCES, tokenizer, args.out_train, args.target_tokens, batch_size=args.batch_size, tag="train")


if __name__ == "__main__":
    main()