import json
import os
import argparse

from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, Regex

DATA_PATH = "data/processed/pretrain.jsonl"
SAVE_DIR = "tokenizer"
VOCAB_SIZE = 32000

SPECIAL_TOKENS = [
    "<pad>", 
    "<unk>", 
    "<|bos|>", 
    "<|eos|>", 
    "<|im_start|>", 
    "<|im_end|>", 
    "<think>", 
    "</think>", 
    ]

PRETOKENIZE_PATTERN = (
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)"""
    r"""|[^\r\n\p{L}\p{N}]?\p{L}+"""
    r"""|\p{N}"""
    r"""| ?[^\s\p{L}\p{N}]+[\r\n]*"""
    r"""|\s*[\r\n]+"""
    r"""|\s+(?!\S)"""
    r"""|\s+"""
    )

def read_texts(jsonl_path: str, max_samples: int | None = None):
    if max_samples is not None and max_samples <= 0:
        return
    count = 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            text = obj.get("text")
            if not isinstance(text, str) or not text:
                continue
            yield text
            count += 1
            if max_samples is not None and count >= max_samples:
                break

def build_tokenizer() -> Tokenizer:

    tokenizer = Tokenizer(models.BPE(unk_token = "<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PRETOKENIZE_PATTERN), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
    tokenizer.decoder = decoders.ByteLevel()

    return tokenizer

def train(tokenizer: Tokenizer, texts, vocab_size: int, length: int = None, min_frequency: int = 2) -> None:
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, 
        special_tokens=SPECIAL_TOKENS, 
        min_frequency=min_frequency, 
        show_progress=True, 
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    tokenizer.train_from_iterator(texts, trainer=trainer, length=length)

def save_and_test(tokenizer: Tokenizer, save_dir: str) -> None:

    special_ids = {t: tokenizer.token_to_id(t) for t in SPECIAL_TOKENS}
    print(f"词表大小：{tokenizer.get_vocab_size()}")
    print(f"Special IDs：{special_ids}")
    for idx, t in enumerate(SPECIAL_TOKENS):
        assert special_ids[t] == idx, f"Special Token {t} 的 ID 错位：期望 {idx}，实际 {special_ids[t]}"

    test_text = (
        "<|im_start|>assistant\n<think>\n"
        "计算 2026 + 1234，注意 x² != x2\n"
        "def add(a, b):\n    return a + b\n"
        "</think>\n结果是 3260。<|im_end|>"
    )
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded.ids, skip_special_tokens=False)
    print(f"切分 token 数：{len(encoded.ids)}")
    print(f"数字切分抽查：{tokenizer.encode('2026').tokens}")
    assert decoded == test_text, f"编解码未无损还原！\n原文: {test_text!r}\n还原: {decoded!r}"
    print("✅ 综合无损编解码验证通过！")

    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, "tokenizer.json")
    tmp_path = out_path + ".tmp"
    try:
        tokenizer.save(tmp_path)
        os.replace(tmp_path, out_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise

def main():

    parser = argparse.ArgumentParser(description="训练 Thymi-2 BPE 分词器")
    parser.add_argument("--data", type=str, default=DATA_PATH)
    parser.add_argument("--save-dir", type=str, default=SAVE_DIR)
    parser.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()

    print(f"读语料：{args.data}")
    texts = read_texts(args.data, max_samples=args.max_samples)

    print("搭骨架...")
    tokenizer = build_tokenizer()

    print(f"训练中（目标词表 {args.vocab_size}）...")
    train(
        tokenizer,
        texts,
        args.vocab_size,
        min_frequency=args.min_frequency,
        length=args.max_samples,
    )

    print("保存并验证...")
    save_and_test(tokenizer, args.save_dir)
    print(f"完成！分词器在 {args.save_dir}/tokenizer.json")


if __name__ == "__main__":
    main()