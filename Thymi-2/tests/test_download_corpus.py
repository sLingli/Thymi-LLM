import json
import os
import sys
import tempfile
import numpy as np
from tokenizer.train_tokenizer import build_tokenizer, train
from data.download_corpus import (
    open_hf_stream,
    parse_args,
    sample_for_tokenizer,
    stream_to_bin,
)


def test_download_corpus_offline():
    sources = [
        {"name": "edu", "ratio": 0.5, "chars_per_tok": 2.0},
        {"name": "wiki", "ratio": 0.2, "chars_per_tok": 2.0},   # 故意设成很快耗尽，测自动补齐！
        {"name": "code", "ratio": 0.3, "chars_per_tok": 3.5},
    ]

    def make_streams():
        return {
            "edu": (f"中文教育文本第{i}条，今天学习大模型预训练。" for i in range(500)),
            "wiki": (f"维基词条第{i}条，苔花如米小。" for i in range(3)),  # 只有 3 条！
            "code": (f"def fn_{i}(x):\n    return x + {i}  # <|eos|> <|im_start|> <think>" for i in range(500)),
        }

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. 测模式 1：抽样写 tok_sample.jsonl + wiki 耗尽自动由 edu/code 补齐 + 单条 max_chars 截断
        sample_path = os.path.join(tmpdir, "tok_sample.jsonl")
        counts = sample_for_tokenizer(
            make_streams(), sources, sample_path, target_docs=20, max_chars=25, max_bytes=10_000_000
        )
        assert sum(counts.values()) == 20 and counts["wiki"] == 3
        assert counts["edu"] > counts["code"] > 0
        assert not os.path.exists(sample_path + ".tmp")
        with open(sample_path, "r", encoding="utf-8") as f:
            texts = [json.loads(line)["text"] for line in f]
        assert all(len(t) <= 25 for t in texts), "sample_for_tokenizer 未执行 max_chars 截断！"

        # 1b. 测 max_bytes 字节上限安全提前停机（不报短流错）
        capped_path = os.path.join(tmpdir, "capped.jsonl")
        cap_counts = sample_for_tokenizer(
            make_streams(), sources, capped_path, target_docs=500, max_chars=4000, max_bytes=200
        )
        assert 0 < sum(cap_counts.values()) < 500

        # 1c. 测短流未达标且未设 allow_short 时必抛 RuntimeError 且不留坏文件
        short_sample = os.path.join(tmpdir, "short.jsonl")
        try:
            sample_for_tokenizer(
                {"only": iter(["短流测试文本"])},
                [{"name": "only", "ratio": 1.0}],
                short_sample,
                target_docs=10,
                allow_short=False,
            )
            raise AssertionError("短流未达标应抛 RuntimeError！")
        except RuntimeError:
            pass
        assert not os.path.exists(short_sample) and not os.path.exists(short_sample + ".tmp")

        # 2. 用抽出来的样本训迷你分词器
        tok = build_tokenizer()
        train(tok, texts * 3, vocab_size=400, min_frequency=2)

        # 3. 测模式 2：多源流式直写 val.bin + train.bin（同一批流，物理零重叠 + Special Token 防污染！）
        live_streams = make_streams()
        val_bin = os.path.join(tmpdir, "val.bin")
        train_bin = os.path.join(tmpdir, "train.bin")

        meta_val = stream_to_bin(live_streams, sources, tok, val_bin, target_tokens=300, batch_size=8, tag="val")
        meta_tr = stream_to_bin(live_streams, sources, tok, train_bin, target_tokens=1000, batch_size=8, tag="train")

        assert os.path.getsize(val_bin) == meta_val["total_tokens"] * 2
        assert os.path.getsize(train_bin) == meta_tr["total_tokens"] * 2
        assert meta_val["bytes_per_token"] > 0 and meta_tr["bytes_per_token"] > 0
        assert meta_val["source_tokens"]["edu"] > 0 and meta_val["source_tokens"]["code"] > 0
        assert meta_tr["source_tokens"]["wiki"] == 0
        assert meta_tr["source_tokens"]["edu"] > meta_tr["source_tokens"]["code"] > 0
        assert not os.path.exists(train_bin + ".tmp") and not os.path.exists(train_bin + ".meta.json.tmp")

        # 3b. 验 code 正文里字面 <|eos|>/<|im_start|>/<think> 未被编码成 Special Token ID！
        mm = np.memmap(train_bin, dtype=np.uint16, mode="r")
        assert len(mm) == meta_tr["total_tokens"]
        eos_id = tok.token_to_id("<|eos|>")
        im_start_id = tok.token_to_id("<|im_start|>")
        think_id = tok.token_to_id("<think>")
        assert int(np.sum(mm == eos_id)) == meta_tr["total_docs"], "正文里的字面 <|eos|> 伪造了文档边界！"
        assert int(np.sum(mm == im_start_id)) == 0, "正文里的字面 <|im_start|> 污染了预训练流！"
        assert int(np.sum(mm == think_id)) == 0, "正文里的字面 <think> 污染了预训练流！"
        del mm
        # 验 tokenizer.encode_special_tokens 已恢复默认值 False
        assert not getattr(tok, "encode_special_tokens", False)

        # 4. 测短流/全源中断：清掉陈旧 .meta.json、删除 .tmp 并抛 RuntimeError（allow_short=True 则放行）
        stale_bin = os.path.join(tmpdir, "stale.bin")
        with open(stale_bin + ".meta.json", "w", encoding="utf-8") as mf:
            mf.write('{"total_tokens": 999999}')
        try:
            stream_to_bin(
                {"only": iter(["短流文本一"])},
                [{"name": "only", "ratio": 1.0}],
                tok,
                stale_bin,
                target_tokens=5000,
                batch_size=4,
                allow_short=False,
            )
            raise AssertionError("语料未达标应抛 RuntimeError！")
        except RuntimeError:
            pass
        assert not os.path.exists(stale_bin + ".meta.json"), "陈旧 .meta.json 未在开局清理！"
        assert not os.path.exists(stale_bin + ".tmp"), "失败后残留 .tmp！"

        meta_short = stream_to_bin(
            {"only": iter(["短流文本允许通过"])},
            [{"name": "only", "ratio": 1.0}],
            tok,
            stale_bin,
            target_tokens=5000,
            batch_size=4,
            allow_short=True,
        )
        assert 0 < meta_short["total_tokens"] < 5000

    # 5. 测 open_hf_stream 临时网络故障指数退避重连 + ds.skip 精准续读（0 丢条 0 重复）
    records = [{"text": f"doc_{i}_" + "内容" * 50} for i in range(6)]
    state = {"calls": 0, "skips": [], "shuffled": []}

    class FakeIterableDataset:
        def __init__(self, items, fail_at_raw_idx=None):
            self._items = items
            self._fail_at = fail_at_raw_idx
            self._offset = 0

        def shuffle(self, seed, buffer_size):
            state["shuffled"].append((seed, buffer_size))
            return self

        def skip(self, n):
            state["skips"].append(n)
            ds = FakeIterableDataset(self._items[n:], fail_at_raw_idx=None)
            ds._offset = n
            return ds

        def __iter__(self):
            for idx, item in enumerate(self._items):
                if self._fail_at is not None and idx == self._fail_at:
                    raise ConnectionError("simulated transient 429/reset")
                yield item

    def fake_loader(repo, *args, **kwargs):
        state["calls"] += 1
        # 第 1 次连接读到第 2 条后抛临时网络异常；第 2 次直接连接异常；第 3 次成功续完
        if state["calls"] == 1:
            return FakeIterableDataset(records, fail_at_raw_idx=2)
        if state["calls"] == 2:
            raise TimeoutError("simulated connect timeout")
        return FakeIterableDataset(records, fail_at_raw_idx=None)

    got = list(
        open_hf_stream(
            {"name": "mock", "repo": "mock/repo", "config": None, "kwargs": {}},
            min_chars=10,
            shuffle_seed=42,
            shuffle_buffer=128,
            max_retries=5,
            max_backoff=0.0,
            _loader=fake_loader,
        )
    )
    assert got == [r["text"] for r in records], f"重连续读丢条或重复：{len(got)} vs {len(records)}"
    assert state["skips"] == [2], f"应精准 skip(2)，实际={state['skips']}"
    assert state["shuffled"][0] == (42, 128), f"未触发 shuffle: {state['shuffled']}"

    # 6. 核验 CLI 新增参数与安全默认值
    old_argv = sys.argv
    try:
        sys.argv = ["download_corpus.py", "--mode", "tokenizer-sample"]
        args = parse_args()
        assert args.sample_docs == 30_000
        assert args.sample_max_chars == 4_000
        assert args.sample_max_bytes == 100_000_000
        assert args.shuffle_buffer == 64
        assert args.allow_short is False
    finally:
        sys.argv = old_argv

    print("✅ download_corpus 双模式 + 退避重连续读 + Special Token 防污染 + 短流拦截 + 原子写全通过！")


if __name__ == "__main__":
    test_download_corpus_offline()