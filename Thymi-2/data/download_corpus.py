import argparse
import gc
import json
import os
import random
import time
import urllib.request
import numpy as np

# 5 源黄金多元配方（全部 100% 公开免授权、支持 Parquet 流式直读，主字段均为 "text"）
SOURCES = [
    {
        "name": "edu_zh",
        "repo": "opencsg/Fineweb-Edu-Chinese-V2.1",
        "config": None,
        "kwargs": {"data_dir": "4_5"},
        "ratio": 0.35,
        "chars_per_tok": 2.0,
    },
    {
        "name": "cosmopedia_zh",
        "repo": "opencsg/chinese-cosmopedia",
        "config": None,
        "kwargs": {},
        "ratio": 0.30,
        "chars_per_tok": 2.0,
        # 单文件 1.16GB / num_row_groups=1 / 解压 2.23GB，走 PyArrow ParquetFile.iter_batches
        # 避开 datasets.ParquetFileFormat.to_batches 在 >2GiB 单 RowGroup 上的数十 GB 内存爆炸！
        "direct_parquet_dir": "data",
    },
    {
        "name": "wiki_zh",
        "repo": "wikimedia/wikipedia",
        "config": "20231101.zh",
        "kwargs": {},
        "ratio": 0.05,
        "chars_per_tok": 2.0,
    },
    {
        "name": "code",
        "repo": "OpenCoder-LLM/opc-fineweb-code-corpus",
        "config": None,
        "kwargs": {},
        "ratio": 0.15,
        "chars_per_tok": 3.5,
    },
    {
        "name": "math",
        "repo": "HuggingFaceTB/finemath",
        "config": "finemath-4plus",
        "kwargs": {},
        "ratio": 0.15,
        "chars_per_tok": 3.5,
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


def _get_hf_headers() -> dict:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        return {}
    if not tok.isascii():
        print("[警告] 检测到 HF_TOKEN 包含非 ASCII 字符（疑似未替换占位符），已自动忽略并以匿名模式拉取。", flush=True)
        return {}
    return {"Authorization": f"Bearer {tok}"}


def _open_direct_parquet_stream(
    src: dict,
    min_chars: int = 80,
    max_chars: int = 50000,
    shuffle_seed: int | None = None,
    max_retries: int = 8,
    max_backoff: float = 60.0,
):
    """低内存直读超大单 RowGroup Parquet 分片（恒定 ~2.1 GB 内存，彻底避开 datasets C++ 内存爆炸）"""
    import fsspec
    import pyarrow as pa
    import pyarrow.parquet as pq

    repo = src["repo"]
    subdir = src.get("direct_parquet_dir", "data").strip("/")
    name = src.get("name", repo)
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    headers = _get_hf_headers()

    tree_url = f"{endpoint}/api/datasets/{repo}/tree/main/{subdir}" if subdir else f"{endpoint}/api/datasets/{repo}/tree/main"
    req = urllib.request.Request(tree_url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        entries = json.loads(resp.read().decode("utf-8"))
    shards = sorted(e["path"] for e in entries if e.get("path", "").endswith(".parquet"))
    if not shards:
        raise RuntimeError(f"数据源 {name} 在 {tree_url} 下未找到任何 .parquet 分片！")
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(shards)

    for shard_idx, shard_path in enumerate(shards):
        url = f"{endpoint}/datasets/{repo}/resolve/main/{shard_path}"
        row_offset = 0
        retries = 0
        while True:
            try:
                open_kw = {"headers": headers} if headers else {}
                with fsspec.open(url, "rb", **open_kw) as f:
                    pf = pq.ParquetFile(f)
                    seen_in_shard = 0
                    for batch in pf.iter_batches(batch_size=512, columns=["text"]):
                        texts = batch.column(0).to_pylist()
                        n_b = len(texts)
                        if seen_in_shard + n_b <= row_offset:
                            seen_in_shard += n_b
                            continue
                        start_i = max(0, row_offset - seen_in_shard)
                        for raw_text in texts[start_i:]:
                            row_offset += 1
                            retries = 0
                            doc = clean_doc(raw_text, min_chars=min_chars, max_chars=max_chars)
                            if doc is not None:
                                yield doc
                        seen_in_shard += n_b
                break
            except Exception as e:
                retries += 1
                if retries > max_retries:
                    print(
                        f"\n[错误] 数据源 {name} 分片 {shard_idx}/{len(shards)} ({shard_path}) "
                        f"连续重试 {max_retries} 次仍失败 ({type(e).__name__}: {e})。",
                        flush=True,
                    )
                    raise
                wait = min(max_backoff, float(2 ** (retries - 1)))
                print(
                    f"\n[重试 {retries}/{max_retries}] 数据源 {name} ({shard_path}) 遇到临时异常 "
                    f"({type(e).__name__}: {e})，{wait:.1f}s 后从分片第 {row_offset:,} 行续连...",
                    flush=True,
                )
                if wait > 0:
                    time.sleep(wait)
            finally:
                gc.collect()
                pa.default_memory_pool().release_unused()


def open_hf_stream(
    src: dict,
    min_chars: int = 80,
    max_chars: int = 50000,
    shuffle_seed: int | None = None,
    shuffle_buffer: int = 64,
    max_retries: int = 8,
    max_backoff: float = 60.0,
    _loader=None,
):
    """打开单个 HF Parquet 流，支持仅读 text 列、轻量化分片混洗与指数退避断线重连"""
    if _loader is None and src.get("direct_parquet_dir"):
        yield from _open_direct_parquet_stream(
            src,
            min_chars=min_chars,
            max_chars=max_chars,
            shuffle_seed=shuffle_seed,
            max_retries=max_retries,
            max_backoff=max_backoff,
        )
        return

    if _loader is None:
        from datasets import load_dataset
        loader = load_dataset
    else:
        loader = _loader

    def _build_ds():
        kw = dict(src["kwargs"])
        try:
            if src["config"] is not None:
                ds = loader(src["repo"], src["config"], split="train", streaming=True, columns=["text"], **kw)
            else:
                ds = loader(src["repo"], split="train", streaming=True, columns=["text"], **kw)
        except (TypeError, ValueError):
            if src["config"] is not None:
                ds = loader(src["repo"], src["config"], split="train", streaming=True, **kw)
            else:
                ds = loader(src["repo"], split="train", streaming=True, **kw)
        if hasattr(ds, "select_columns"):
            try:
                ds = ds.select_columns(["text"])
            except Exception:
                pass
        if shuffle_seed is not None and shuffle_buffer > 0:
            ds = ds.shuffle(seed=shuffle_seed, buffer_size=shuffle_buffer)
        return ds

    raw_seen = 0
    retries = 0
    name = src.get("name", src.get("repo", "unknown"))

    while True:
        try:
            ds = _build_ds()
            if raw_seen > 0:
                ds = ds.skip(raw_seen)
            it = iter(ds)
            while True:
                try:
                    item = next(it)
                except StopIteration:
                    return
                raw_seen += 1
                retries = 0
                doc = clean_doc(item.get("text", ""), min_chars=min_chars, max_chars=max_chars)
                if doc is not None:
                    yield doc
        except Exception as e:
            retries += 1
            if retries > max_retries:
                print(
                    f"\n[错误] 数据源 {name} 连续重试 {max_retries} 次仍失败 "
                    f"({type(e).__name__}: {e})，已消费原始条数={raw_seen:,}。",
                    flush=True,
                )
                raise
            wait = min(max_backoff, float(2 ** (retries - 1)))
            print(
                f"\n[重试 {retries}/{max_retries}] 数据源 {name} 遇到临时异常 "
                f"({type(e).__name__}: {e})，{wait:.1f}s 后从原始第 {raw_seen:,} 条续连...",
                flush=True,
            )
            if wait > 0:
                time.sleep(wait)


def sample_for_tokenizer(
    streams: dict,
    sources: list,
    out_jsonl: str,
    target_docs: int = 30_000,
    max_chars: int = 4_000,
    max_bytes: int = 100_000_000,
    allow_short: bool = False,
) -> dict:
    """模式 1：按 5 源黄金比例抽取混合文本样本（限单条字符与总字节上限防中文 BPE OOM）"""
    os.makedirs(os.path.dirname(out_jsonl) or ".", exist_ok=True)
    tmp_jsonl = out_jsonl + ".tmp"
    active = list(sources)
    counts = {s["name"]: 0 for s in sources}
    total = 0
    total_bytes = 0
    t0 = time.time()

    try:
        with open(tmp_jsonl, "w", encoding="utf-8") as f:
            while total < target_docs and active:
                if max_bytes is not None and max_bytes > 0 and total_bytes >= max_bytes:
                    break
                # 最小完成比调度：谁的“已抽条数 / 目标占比”最低，下一条就抽谁！
                src = min(active, key=lambda s: counts[s["name"]] / s["ratio"])
                name = src["name"]
                try:
                    doc = next(streams[name])
                except StopIteration:
                    print(f"\n[提示] 数据源 {name} 已自然耗尽，剩余配额由其余源按比例补齐。", flush=True)
                    active.remove(src)
                    continue
                except Exception as e:
                    print(
                        f"\n[警告] 数据源 {name} 多次重试后异常中断 ({type(e).__name__}: {e})，"
                        f"剩余配额由其余源按比例补齐。",
                        flush=True,
                    )
                    active.remove(src)
                    continue

                if max_chars is not None and max_chars > 0 and len(doc) > max_chars:
                    doc = doc[:max_chars]

                f.write(json.dumps({"text": doc}, ensure_ascii=False) + "\n")
                counts[name] += 1
                total += 1
                total_bytes += len(doc.encode("utf-8"))
                if total % 5_000 == 0:
                    print(
                        f"  [分词样本] {total:,}/{target_docs:,} 条 | "
                        f"{total_bytes/1e6:.1f} MB | 耗时 {time.time()-t0:.1f}s | {counts}",
                        flush=True,
                    )

        hit_byte_cap = max_bytes is not None and max_bytes > 0 and total_bytes >= max_bytes
        if total == 0:
            raise RuntimeError("分词器抽样失败：未能从任何数据源获取到有效样本（0 条）！")
        if not allow_short and total < target_docs and not hit_byte_cap:
            raise RuntimeError(
                f"分词器抽样不足：仅获取 {total:,}/{target_docs:,} 条"
                f"（{total_bytes/1e6:.1f} MB），所有数据源已耗尽或中断！"
            )
        os.replace(tmp_jsonl, out_jsonl)
    except Exception:
        if os.path.exists(tmp_jsonl):
            try:
                os.remove(tmp_jsonl)
            except OSError:
                pass
        raise

    print(
        f"✅ 分词器混合样本就绪：{out_jsonl} "
        f"({total:,} 条, {total_bytes/1e6:.1f} MB, {counts})"
    )
    return counts


def stream_to_bin(
    streams: dict,
    sources: list,
    tokenizer,
    out_path: str,
    target_tokens: int,
    batch_size: int = 512,
    tag: str = "train",
    allow_short: bool = False,
) -> dict:
    """模式 2 核心：从多源流直接批量编码并原子落盘 uint16 .bin + .meta.json（零中间大文件！）"""
    assert tokenizer.get_vocab_size() <= 65535, "词表超出 uint16 上限！"
    eos_id = tokenizer.token_to_id("<|eos|>")
    assert eos_id is not None, "分词器缺少 <|eos|>！"

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    meta_path = out_path + ".meta.json"
    tmp_bin = out_path + ".tmp"
    tmp_meta = meta_path + ".tmp"

    # 开局先清理可能残留的陈旧 .meta.json，彻底避免半截文件配陈旧元信息误判完整
    if os.path.exists(meta_path):
        os.remove(meta_path)

    active = list(sources)
    src_tokens = {s["name"]: 0 for s in sources}
    est_tokens = {s["name"]: 0 for s in sources}
    total_docs = 0
    total_tokens = 0
    total_utf8_bytes = 0
    t0 = time.time()
    report_step = max(1_000_000, target_tokens // 50)
    next_report = report_step

    has_enc_special = hasattr(tokenizer, "encode_special_tokens")
    prev_enc_special = tokenizer.encode_special_tokens if has_enc_special else None
    if has_enc_special:
        # 预训练正文禁用 Special Token 字面量匹配，防止代码/网页里的 <|eos|>/<|im_start|>/<think> 伪造文档边界
        tokenizer.encode_special_tokens = True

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
    try:
        with open(tmp_bin, "wb") as out_f:
            while total_tokens < target_tokens and active:
                src = min(active, key=lambda s: est_tokens[s["name"]] / s["ratio"])
                name = src["name"]
                try:
                    doc = next(streams[name])
                except StopIteration:
                    print(f"\n[提示] 数据源 {name} 已自然耗尽，剩余配额由其余源按比例补齐。", flush=True)
                    active.remove(src)
                    continue
                except Exception as e:
                    print(
                        f"\n[警告] 数据源 {name} 多次重试后异常中断 ({type(e).__name__}: {e})，"
                        f"剩余配额由其余源按比例补齐。",
                        flush=True,
                    )
                    active.remove(src)
                    continue

                pending.append((name, doc))
                cpt = float(src.get("chars_per_tok", 2.0))
                est_tokens[name] += max(1, int(len(doc) / cpt))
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
                        while next_report <= total_tokens:
                            next_report += report_step

            if pending and total_tokens < target_tokens:
                flush(pending, out_f)
                pending.clear()

        if total_tokens == 0 and target_tokens > 0:
            raise RuntimeError(f"[{tag}] 语料打包失败：写入 0 tokens（所有数据源均无数据或失败）！")
        if total_tokens < target_tokens and not allow_short:
            raise RuntimeError(
                f"[{tag}] 语料未达标：仅写入 {total_tokens:,}/{target_tokens:,} tokens，"
                f"所有数据源已提前耗尽或中断！（如需允许短流调试请传 --allow-short）"
            )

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
        with open(tmp_meta, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, ensure_ascii=False, indent=2)

        os.replace(tmp_bin, out_path)
        os.replace(tmp_meta, meta_path)
    except Exception:
        for p in (tmp_bin, tmp_meta):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
        raise
    finally:
        if has_enc_special:
            tokenizer.encode_special_tokens = prev_enc_special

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
    parser.add_argument("--sample-docs", type=int, default=30_000, help="分词器抽样条数上限（默认 30k 兼容 12GB CPU）")
    parser.add_argument("--sample-max-chars", type=int, default=4_000, help="分词器单条最大字符数")
    parser.add_argument("--sample-max-bytes", type=int, default=100_000_000, help="分词器抽样总 UTF-8 字节上限（默认 ~100MB，兼容 12GB 标准 CPU）")
    parser.add_argument("--shuffle-buffer", type=int, default=64, help="单流混洗缓冲条数（默认 64，已全局打乱 Parquet 分片且极省内存；0=关闭）")
    parser.add_argument("--tokenizer", type=str, default="tokenizer/tokenizer.json")
    parser.add_argument("--out-train", type=str, default="data/processed/pretrain.bin")
    parser.add_argument("--out-val", type=str, default="data/processed/val.bin")
    parser.add_argument("--target-tokens", type=int, default=10_000_000_000, help="默认 10B Tokens！")
    parser.add_argument("--val-tokens", type=int, default=4_096_000, help="独立验证集 ~4.1M tok (2000 块 × 2048)")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--allow-short", action="store_true", help="允许短流未达标不报错（仅单测/调试用）")
    parser.add_argument("--hf-mirror", action="store_true", help="国内本地调试可用；Colab 海外机房请勿开！")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.hf_mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    tok = os.environ.get("HF_TOKEN", "")
    if tok and not tok.isascii():
        print("[警告] 检测到 HF_TOKEN 包含非 ASCII 字符（疑似占位符），已自动清除并回退匿名模式。", flush=True)
        os.environ.pop("HF_TOKEN", None)

    if args.mode == "tokenizer-sample":
        # 用独立 seed=123 缓冲混洗，避免与 pretrain-bin 的 val.bin 头部 100% 重叠及维基老词条 ID 偏置
        streams = {
            s["name"]: open_hf_stream(
                s,
                max_chars=args.sample_max_chars,
                shuffle_seed=123 + i,
                shuffle_buffer=args.shuffle_buffer,
            )
            for i, s in enumerate(SOURCES)
        }
        sample_for_tokenizer(
            streams,
            SOURCES,
            args.sample_out,
            target_docs=args.sample_docs,
            max_chars=args.sample_max_chars,
            max_bytes=args.sample_max_bytes,
            allow_short=args.allow_short,
        )
    else:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(args.tokenizer)
        streams = {
            s["name"]: open_hf_stream(
                s,
                max_chars=50000,
                shuffle_seed=42 + i,
                shuffle_buffer=args.shuffle_buffer,
            )
            for i, s in enumerate(SOURCES)
        }
        # 先从同一批混洗流的头部物理切出独立验证集，再继续往后拉 10B 训练集（保证零重叠！）
        stream_to_bin(
            streams,
            SOURCES,
            tokenizer,
            args.out_val,
            args.val_tokens,
            batch_size=args.batch_size,
            tag="val",
            allow_short=args.allow_short,
        )
        stream_to_bin(
            streams,
            SOURCES,
            tokenizer,
            args.out_train,
            args.target_tokens,
            batch_size=args.batch_size,
            tag="train",
            allow_short=args.allow_short,
        )


if __name__ == "__main__":
    main()