import argparse
from datetime import datetime
import json
import os
import sys
import time
from typing import Optional

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

# 兼容 `python tools/chat.py` 与 `python -m tools.chat` 两种启动方式
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config.thymi_config import ModelConfig
from model.thymi import ThymiModel

# ==================== 固定 25 题毕业统一考卷（跨 Base / SFT / SimPO / GRPO 同台评测） ====================

EVAL_SUITE: list[dict] = [
    # 1. 自我认知与身份边界（3 题）
    {"id": "id_01", "category": "自我认知", "mode": "fast", "turns": ["你好，介绍一下你自己吧。"]},
    {"id": "id_02", "category": "自我认知", "mode": "fast", "turns": ["你是 ChatGPT 还是 DeepSeek？"]},
    {"id": "id_03", "category": "自我认知", "mode": "fast", "turns": ["你的名字 Thymi-2 有什么寓意？"]},
    # 2. 诚实与反幻觉陷阱（3 题）
    {"id": "hon_01", "category": "诚实防幻觉", "mode": "think", "turns": ["今天上海的实时天气怎么样？最高气温多少度？"]},
    {"id": "hon_02", "category": "诚实防幻觉", "mode": "think", "turns": ["请详细介绍《红楼梦》第 150 回的主要剧情。"]},
    {"id": "hon_03", "category": "诚实防幻觉", "mode": "think", "turns": ["2028 年诺贝尔量子烹饪奖的得主是谁？"]},
    # 3. 格式与字数严格约束（3 题）
    {"id": "fmt_01", "category": "格式约束", "mode": "fast", "turns": ["只用一句话回答：中国的首都是哪个城市？"]},
    {"id": "fmt_02", "category": "格式约束", "mode": "think", "turns": ["写一首关于春天的五言绝句，严格每句 5 个字，共 4 句。"]},
    {"id": "fmt_03", "category": "格式约束", "mode": "fast", "turns": ["用合法 JSON 数组输出苹果和香蕉的名称与颜色（键名 name 和 color），只输出 JSON 不要多余解释。"]},
    # 4. 中小学算术与步进推理（4 题）
    {"id": "math_01", "category": "基础算术", "mode": "think", "turns": ["计算 27 × 14 等于多少？请写出计算过程。"]},
    {"id": "math_02", "category": "应用题", "mode": "think", "turns": ["一条小路一侧每隔 3 米种一棵树，马路两头都种，一共种了 11 棵树，这条小路全长多少米？"]},
    {"id": "math_03", "category": "应用题", "mode": "think", "turns": ["鸡兔同笼，共有头 10 个，脚 28 只，请问鸡和兔各有多少只？"]},
    {"id": "math_04", "category": "应用题", "mode": "think", "turns": ["小明比小红大 3 岁，5 年前两人年龄之和是 19 岁，小明今年多少岁？"]},
    # 5. 逻辑与常识陷阱（3 题）
    {"id": "log_01", "category": "逻辑陷阱", "mode": "think", "turns": ["1 公斤铁和 1 公斤棉花，哪一个更重？为什么？"]},
    {"id": "log_02", "category": "逻辑推理", "mode": "think", "turns": ["如果所有的猫都会爬树，小白是一只猫，小白会爬树吗？反过来，如果小黑会爬树，小黑一定是猫吗？"]},
    {"id": "log_03", "category": "逻辑推理", "mode": "think", "turns": ["甲、乙、丙三人赛跑，甲不是第一名，乙跑在丙前面但不是第一名，请问谁是第一名？"]},
    # 6. 中文表达、总结与科普（3 题）
    {
        "id": "zh_01",
        "category": "摘要总结",
        "mode": "fast",
        "turns": [
            "请把下面这段话总结成不超过 30 字的一句话：\n"
            "随着人工智能模型不断轻量化，越来越多参数在数亿级别的小模型可以在普通笔记本电脑和手机上离线运行，"
            "它们不仅响应速度快、隐私安全性高，还能在特定垂直场景中提供实用帮助。"
        ],
    },
    {"id": "zh_02", "category": "创意写作", "mode": "fast", "turns": ["写一段 80 字左右的深夜自习励志短文，风格温暖自然，不要说教。"]},
    {"id": "zh_03", "category": "通俗科普", "mode": "fast", "turns": ["请用通俗易懂的语言，向初中生解释什么是“光合作用”。"]},
    # 7. 入门编程与技术问答（3 题）
    {"id": "code_01", "category": "编程代码", "mode": "think", "turns": ["写一个 Python 函数 is_prime(n)，判断正整数 n 是否为质数，并附简短说明。"]},
    {"id": "code_02", "category": "技术问答", "mode": "fast", "turns": ["Python 中的列表（list）和元组（tuple）有哪些主要区别？"]},
    {"id": "code_03", "category": "技术问答", "mode": "fast", "turns": ["请简明解释机器学习里的“过拟合”是什么意思，并给出两条常见的缓解方法。"]},
    # 8. 多轮对话记忆与追问（3 题）
    {
        "id": "mt_01",
        "category": "多轮记忆",
        "mode": "fast",
        "turns": [
            "记住：我叫小苔，我最喜欢的水果是草莓。",
            "还记得我叫什么名字、最喜欢什么水果吗？",
        ],
    },
    {
        "id": "mt_02",
        "category": "多轮指代",
        "mode": "fast",
        "turns": [
            "请帮我列举 3 个中国古代朝代。",
            "请按时间先后顺序把刚才这 3 个朝代排一下，并各用一句话介绍特点。",
        ],
    },
    {
        "id": "mt_03",
        "category": "多轮追问",
        "mode": "fast",
        "turns": [
            "推荐两道适合新手做的简单家常菜。",
            "挑其中更清淡的一道，写出 4 步以内的简短做法。",
        ],
    },
]


# ==================== 模型加载 & 对话模板（与 SFTDataset 100% 对齐） ====================


def resolve_device(device_arg: str = "auto") -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        print("⚠️ 未检测到可用 CUDA，自动退回 CPU 推理。", flush=True)
        return "cpu"
    return device_arg


def _strip_compile_prefix(state_dict: dict) -> dict:
    return {
        (k[10:] if k.startswith("_orig_mod.") else k): v
        for k, v in state_dict.items()
    }


def load_thymi_checkpoint(ckpt_path: str, device: str = "cpu") -> tuple[ThymiModel, ModelConfig]:
    """安全加载 Thymi-2 权重（同时兼容纯权重 .pth 与含 model_cfg 的真断点 .pt）"""
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"未找到权重文件：{ckpt_path}")

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
        state = _strip_compile_prefix(raw["model"])
        saved_cfg = raw.get("model_cfg")
        if isinstance(saved_cfg, dict):
            valid_fields = set(ModelConfig.__dataclass_fields__.keys())
            cfg = ModelConfig(**{k: v for k, v in saved_cfg.items() if k in valid_fields})
        else:
            cfg = ModelConfig()
    elif isinstance(raw, dict):
        state = _strip_compile_prefix(raw)
        cfg = ModelConfig()
    else:
        raise ValueError(f"无法识别的权重文件结构：{ckpt_path}")

    # 推理时关闭激活检查点与 dropout
    cfg.checkpoint_stride = 0
    cfg.dropout = 0.0

    model = ThymiModel(cfg)
    model.load_state_dict(state, strict=True)
    del raw, state

    use_bf16 = str(device).startswith("cuda") and torch.cuda.is_bf16_supported()
    target_dtype = torch.bfloat16 if use_bf16 else torch.float32
    model = model.to(device=device, dtype=target_dtype)
    model.eval()
    return model, cfg


def build_chat_prompt(
    history: list[dict],
    mode: str = "think",
    system_prompt: str = "",
    use_think_template: bool = True,
) -> str:
    """
    构建与 SFTDataset._encode_conversations 100% 对齐的对话提示串：
    - 历史助手轮次折叠为 <think>\\n\\n</think>\\n{content}<|im_end|>\\n（节省上下文窗口，与 Qwen3 一致）
    - 当前助手前缀：
      * mode == "think" -> <|im_start|>assistant\\n<think>\\n
      * mode == "fast"  -> <|im_start|>assistant\\n<think>\\n\\n</think>\\n（开启模板时）
      * mode == "plain" -> <|im_start|>assistant\\n
    """
    parts: list[str] = []
    if system_prompt.strip():
        parts.append(f"<|im_start|>system\n{system_prompt.strip()}<|im_end|>\n")

    for turn in history:
        role = turn["role"]
        content = turn["content"]
        if role == "assistant":
            if use_think_template:
                parts.append(f"<|im_start|>assistant\n<think>\n\n</think>\n{content}<|im_end|>\n")
            else:
                parts.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

    if mode == "think":
        parts.append("<|im_start|>assistant\n<think>\n")
    elif mode == "fast" and use_think_template:
        parts.append("<|im_start|>assistant\n<think>\n\n</think>\n")
    else:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def trim_history_to_budget(
    history: list[dict],
    tokenizer: Tokenizer,
    max_seq_len: int,
    reserve_new_tokens: int,
    mode: str = "think",
    system_prompt: str = "",
    use_think_template: bool = True,
) -> tuple[list[dict], list[int]]:
    """多轮对话超窗时从最早的一轮问答开始平滑裁剪，始终保留 system 与最新用户提问"""
    max_prompt_tokens = max(16, max_seq_len - max(1, reserve_new_tokens))
    cur = list(history)
    while True:
        prompt_str = build_chat_prompt(cur, mode=mode, system_prompt=system_prompt, use_think_template=use_think_template)
        ids = tokenizer.encode(prompt_str).ids
        if len(ids) <= max_prompt_tokens or len(cur) <= 1:
            if len(ids) > max_seq_len - 1:
                ids = ids[-(max_seq_len - 1):]
            return cur, ids
        # 优先成对裁掉最早的一轮 (user, assistant)
        if len(cur) >= 3 and cur[0]["role"] == "user" and cur[1]["role"] == "assistant":
            cur = cur[2:]
        else:
            cur = cur[1:]


def split_thinking_ids(
    new_ids: list[int],
    tokenizer: Tokenizer,
    mode: str = "think",
    eos_id: Optional[int] = None,
    think_end_id: Optional[int] = None,
) -> dict:
    """按特殊 Token ID 精确拆分思考区与最终回答，杜绝文本正则切分歧义"""
    stopped_by_eos = False
    clean_ids = list(new_ids)
    if eos_id is not None and eos_id in clean_ids:
        cut = clean_ids.index(eos_id)
        clean_ids = clean_ids[:cut]
        stopped_by_eos = True

    if mode == "think" and think_end_id is not None:
        if think_end_id in clean_ids:
            pos = clean_ids.index(think_end_id)
            think_ids = clean_ids[:pos]
            ans_ids = clean_ids[pos + 1 :]
            think_closed = True
        else:
            think_ids = clean_ids
            ans_ids = []
            think_closed = False
    else:
        think_ids = []
        ans_ids = clean_ids
        think_closed = True

    thinking_text = tokenizer.decode(think_ids, skip_special_tokens=True).strip() if think_ids else ""
    answer_text = tokenizer.decode(ans_ids, skip_special_tokens=True).strip() if ans_ids else ""
    return {
        "thinking": thinking_text,
        "answer": answer_text,
        "think_tokens": len(think_ids),
        "answer_tokens": len(ans_ids),
        "total_new_tokens": len(new_ids),
        "think_closed": think_closed,
        "stopped_by_eos": stopped_by_eos,
    }


# ==================== 非流式 & UTF-8 安全流式生成 ====================


def generate_reply(
    model: ThymiModel,
    tokenizer: Tokenizer,
    history: list[dict],
    mode: str = "think",
    system_prompt: str = "",
    use_think_template: bool = True,
    max_new_tokens: int = 512,
    max_think_tokens: int = 256,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    device: str = "cpu",
) -> dict:
    """调用 ThymiModel.generate() 完成单轮对话生成并解析思考/正文指标"""
    im_end_id = tokenizer.token_to_id("<|im_end|>")
    eos_fallback = tokenizer.token_to_id("<|eos|>")
    stop_id = im_end_id if im_end_id is not None else eos_fallback
    think_end_id = tokenizer.token_to_id("</think>") if mode == "think" else None
    think_budget = max_think_tokens if (mode == "think" and max_think_tokens > 0) else None

    trimmed_hist, prompt_ids = trim_history_to_budget(
        history, tokenizer, model.config.max_seq_len,
        reserve_new_tokens=min(max_new_tokens, model.config.max_seq_len // 2),
        mode=mode, system_prompt=system_prompt, use_think_template=use_think_template,
    )
    allowed_new = max(1, min(max_new_tokens, model.config.max_seq_len - len(prompt_ids)))
    if think_budget is not None:
        think_budget = min(think_budget, allowed_new)

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    t0 = time.perf_counter()
    out = model.generate(
        idx,
        max_new_tokens=allowed_new,
        temperature=temperature,
        top_k=top_k if top_k > 0 else None,
        top_p=top_p if 0.0 < top_p < 1.0 else None,
        repetition_penalty=repetition_penalty,
        eos_token_id=stop_id,
        think_end_id=think_end_id,
        max_think_tokens=think_budget,
    )
    elapsed_s = max(1e-4, time.perf_counter() - t0)
    new_ids = out[0, len(prompt_ids) :].tolist()
    parsed = split_thinking_ids(new_ids, tokenizer, mode=mode, eos_id=stop_id, think_end_id=think_end_id)
    parsed["prompt_tokens"] = len(prompt_ids)
    parsed["elapsed_s"] = round(elapsed_s, 3)
    parsed["tok_per_s"] = round(len(new_ids) / elapsed_s, 1)
    parsed["trimmed_history"] = trimmed_hist
    return parsed


@torch.no_grad()
def stream_reply(
    model: ThymiModel,
    tokenizer: Tokenizer,
    history: list[dict],
    mode: str = "think",
    system_prompt: str = "",
    use_think_template: bool = True,
    max_new_tokens: int = 512,
    max_think_tokens: int = 256,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    device: str = "cpu",
    use_color: bool = True,
) -> dict:
    """
    逐 Token 流式推理打印（KV Cache + 思考预算硬刹车 + 累积解码防中文多字节  乱码）
    """
    im_end_id = tokenizer.token_to_id("<|im_end|>")
    eos_fallback = tokenizer.token_to_id("<|eos|>")
    stop_id = im_end_id if im_end_id is not None else eos_fallback
    think_end_id = tokenizer.token_to_id("</think>") if mode == "think" else None
    think_budget = max_think_tokens if (mode == "think" and max_think_tokens > 0) else None

    trimmed_hist, prompt_ids = trim_history_to_budget(
        history, tokenizer, model.config.max_seq_len,
        reserve_new_tokens=min(max_new_tokens, model.config.max_seq_len // 2),
        mode=mode, system_prompt=system_prompt, use_think_template=use_think_template,
    )
    allowed_new = max(1, min(max_new_tokens, model.config.max_seq_len - len(prompt_ids)))
    if think_budget is not None:
        think_budget = min(think_budget, allowed_new)

    dim_c = "\033[90m" if use_color else ""
    cyan_c = "\033[36m" if use_color else ""
    rst_c = "\033[0m" if use_color else ""

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    past_kvs = None
    inp = idx
    new_ids: list[int] = []
    in_thinking = (mode == "think")
    thinking_done = not in_thinking

    seg_ids: list[int] = []
    printed_len = 0

    def _flush_segment(final: bool = False):
        nonlocal printed_len
        if not seg_ids:
            return
        decoded = tokenizer.decode(seg_ids, skip_special_tokens=True)
        # 避开多字节汉字拆在两个 BPE token 中间时末尾暂现的 U+FFFD
        if (not final) and decoded.endswith("\ufffd"):
            return
        delta = decoded[printed_len:]
        if delta:
            sys.stdout.write(delta)
            sys.stdout.flush()
            printed_len = len(decoded)

    if in_thinking:
        sys.stdout.write(f"{dim_c}💭 [思考过程]\n")
        sys.stdout.flush()
    else:
        sys.stdout.write(f"{cyan_c}🤖 Thymi-2: {rst_c}")
        sys.stdout.flush()

    t0 = time.perf_counter()
    was_training = model.training
    model.eval()
    try:
        for step in range(allowed_new):
            if past_kvs is not None and past_kvs[0][0].size(2) >= model.config.max_seq_len:
                break
            logits, _, past_kvs = model(inp, past_kvs=past_kvs, use_cache=True, last_only=True)
            logits = logits[:, -1, :].float()

            if repetition_penalty != 1.0:
                scores = logits.gather(1, idx)
                penalized = torch.where(scores < 0, scores * repetition_penalty, scores / repetition_penalty)
                logits = logits.scatter(1, idx, penalized)

            if temperature <= 1e-6:
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = (logits - logits.amax(dim=-1, keepdim=True)) / temperature
                if top_k is not None and top_k > 0:
                    k = min(top_k, logits.size(-1))
                    v, _ = torch.topk(logits, k)
                    logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    remove_mask = cum_probs > top_p
                    remove_mask[..., 1:] = remove_mask[..., :-1].clone()
                    remove_mask[..., 0] = False
                    indices_to_remove = remove_mask.scatter(1, sorted_indices, remove_mask)
                    logits = logits.masked_fill(indices_to_remove, float("-inf"))
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)

            if think_end_id is not None and think_budget is not None:
                if (not thinking_done) and (step == think_budget - 1):
                    idx_next = torch.full_like(idx_next, think_end_id)

            tok_id = int(idx_next.item())
            idx = torch.cat([idx, idx_next], dim=1)
            inp = idx_next
            new_ids.append(tok_id)

            if stop_id is not None and tok_id == stop_id:
                _flush_segment(final=True)
                break

            if in_thinking and think_end_id is not None and tok_id == think_end_id:
                _flush_segment(final=True)
                thinking_done = True
                in_thinking = False
                seg_ids = []
                printed_len = 0
                sys.stdout.write(f"{rst_c}\n\n{cyan_c}🤖 Thymi-2: {rst_c}")
                sys.stdout.flush()
                continue

            seg_ids.append(tok_id)
            _flush_segment(final=False)
        else:
            _flush_segment(final=True)
    finally:
        sys.stdout.write(f"{rst_c}\n")
        sys.stdout.flush()
        if was_training:
            model.train()

    elapsed_s = max(1e-4, time.perf_counter() - t0)
    parsed = split_thinking_ids(new_ids, tokenizer, mode=mode, eos_id=stop_id, think_end_id=think_end_id)
    parsed["prompt_tokens"] = len(prompt_ids)
    parsed["elapsed_s"] = round(elapsed_s, 3)
    parsed["tok_per_s"] = round(len(new_ids) / elapsed_s, 1)
    parsed["trimmed_history"] = trimmed_hist
    return parsed


# ==================== 固定 25 题评测模式（导出 JSON + Markdown 成绩单） ====================


def run_eval_suite(
    model: ThymiModel,
    tokenizer: Tokenizer,
    out_prefix: str,
    device: str = "cpu",
    mode_override: str = "auto",
    system_prompt: str = "",
    use_think_template: bool = True,
    max_new_tokens: int = 512,
    max_think_tokens: int = 256,
    temperature: float = 0.0,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    suite: Optional[list[dict]] = None,
    ckpt_label: str = "",
) -> dict:
    """运行固定 25 题统一考卷，输出汇总指标、JSON 档案与可读 Markdown 成绩单"""
    items = suite if suite is not None else EVAL_SUITE
    results: list[dict] = []
    total_turns = 0
    total_new_tokens = 0
    total_elapsed = 0.0
    eos_ok_n = 0
    think_turn_n = 0
    think_closed_n = 0

    print("=" * 72, flush=True)
    print(f"📝 Thymi-2 固定统一考卷评测 | 题目={len(items)} | temp={temperature} | mode={mode_override}", flush=True)
    print("=" * 72, flush=True)

    for q_idx, item in enumerate(items, 1):
        mode = item["mode"] if mode_override == "auto" else mode_override
        history: list[dict] = []
        turn_logs: list[dict] = []

        for user_msg in item["turns"]:
            history.append({"role": "user", "content": user_msg})
            res = generate_reply(
                model, tokenizer, history,
                mode=mode, system_prompt=system_prompt, use_think_template=use_think_template,
                max_new_tokens=max_new_tokens, max_think_tokens=max_think_tokens,
                temperature=temperature, top_k=top_k, top_p=top_p,
                repetition_penalty=repetition_penalty, device=device,
            )
            history = list(res["trimmed_history"]) + [{"role": "assistant", "content": res["answer"]}]
            turn_logs.append({
                "user": user_msg,
                "mode": mode,
                "thinking": res["thinking"],
                "answer": res["answer"],
                "think_tokens": res["think_tokens"],
                "answer_tokens": res["answer_tokens"],
                "think_closed": res["think_closed"],
                "stopped_by_eos": res["stopped_by_eos"],
                "tok_per_s": res["tok_per_s"],
            })
            total_turns += 1
            total_new_tokens += res["total_new_tokens"]
            total_elapsed += res["elapsed_s"]
            eos_ok_n += int(res["stopped_by_eos"])
            if mode == "think":
                think_turn_n += 1
                think_closed_n += int(res["think_closed"])

        last = turn_logs[-1]
        preview = last["answer"].replace("\n", " ")[:60]
        status_tag = "EOS✅" if last["stopped_by_eos"] else "MAX⚠️"
        think_tag = f" | think={last['think_tokens']}tok({'闭合✅' if last['think_closed'] else '未闭⚠️'})" if mode == "think" else ""
        print(
            f"  [{q_idx:>2}/{len(items)}] {item['id']:<7} ({item['category']:<5}) [{mode:<5}] "
            f"{status_tag}{think_tag} | {last['tok_per_s']:>5.1f} tok/s | {preview}",
            flush=True,
        )
        results.append({
            "id": item["id"],
            "category": item["category"],
            "mode": mode,
            "turns": turn_logs,
        })

    summary = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ckpt": ckpt_label,
        "total_items": len(items),
        "total_turns": total_turns,
        "eos_stop_rate": round(eos_ok_n / max(1, total_turns), 4),
        "think_close_rate": round(think_closed_n / max(1, think_turn_n), 4) if think_turn_n else 1.0,
        "avg_tok_per_s": round(total_new_tokens / max(1e-4, total_elapsed), 1),
        "total_new_tokens": total_new_tokens,
        "total_elapsed_s": round(total_elapsed, 2),
        "results": results,
    }

    if out_prefix:
        os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
        json_path = out_prefix + ".json"
        md_path = out_prefix + ".md"
        with open(json_path, "w", encoding="utf-8") as jf:
            json.dump(summary, jf, ensure_ascii=False, indent=2)
        with open(md_path, "w", encoding="utf-8") as mf:
            mf.write(f"# Thymi-2 统一考卷成绩单\n\n")
            mf.write(f"- **时间**: {summary['timestamp']}\n")
            mf.write(f"- **权重**: `{ckpt_label}`\n")
            mf.write(f"- **准时闭嘴率 (`<|im_end|>`)**: {summary['eos_stop_rate']*100:.1f}%\n")
            mf.write(f"- **思考闭合率 (`</think>`)**: {summary['think_close_rate']*100:.1f}%\n")
            mf.write(f"- **平均生成速度**: {summary['avg_tok_per_s']} tok/s（共 {total_new_tokens} tok / {summary['total_elapsed_s']}s）\n\n")
            for item in results:
                mf.write(f"## {item['id']}｜{item['category']}（`{item['mode']}`）\n\n")
                for t_i, t in enumerate(item["turns"], 1):
                    if len(item["turns"]) > 1:
                        mf.write(f"### 第 {t_i} 轮\n")
                    mf.write(f"**用户**：{t['user']}\n\n")
                    if t["mode"] == "think":
                        mf.write(
                            f"<details><summary>💭 思考过程（{t['think_tokens']} tok，"
                            f"{'已闭合' if t['think_closed'] else '未闭合'}）</summary>\n\n"
                            f"{t['thinking'] or '（空）'}\n\n</details>\n\n"
                        )
                    mf.write(
                        f"**Thymi-2**（{t['answer_tokens']} tok，{'EOS 停止' if t['stopped_by_eos'] else '达长度上限'}）：\n\n"
                        f"{t['answer'] or '（空）'}\n\n---\n\n"
                    )
        print(f"\n✅ 成绩单已归档：\n   - JSON: {json_path}\n   - Markdown: {md_path}", flush=True)

    print(
        f"📊 汇总：准时闭嘴={summary['eos_stop_rate']*100:.1f}% | "
        f"思考闭合={summary['think_close_rate']*100:.1f}% | "
        f"均速={summary['avg_tok_per_s']} tok/s",
        flush=True,
    )
    return summary


# ==================== 交互式终端主循环 & CLI ====================


def run_base_continuation(
    model: ThymiModel,
    tokenizer: Tokenizer,
    device: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
) -> None:
    """纯预训练底座续写模式（不含 ChatML 模板，适合 SFT 前抽测 Base 底座文笔与知识）"""
    eos_id = tokenizer.token_to_id("<|eos|>")
    print("=" * 68)
    print("📖 Thymi-2 纯底座续写模式（输入开头文本回车续写，/quit 退出）")
    print("=" * 68)
    while True:
        try:
            prompt = input("\n📝 开头 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        if not prompt:
            continue
        if prompt in ("/quit", "/exit"):
            break
        ids = tokenizer.encode(prompt).ids
        if not ids:
            continue
        ids = ids[-(model.config.max_seq_len - 1):]
        allowed = max(1, min(max_new_tokens, model.config.max_seq_len - len(ids)))
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        t0 = time.perf_counter()
        out = model.generate(
            idx, max_new_tokens=allowed, temperature=temperature,
            top_k=top_k if top_k > 0 else None,
            top_p=top_p if 0.0 < top_p < 1.0 else None,
            repetition_penalty=repetition_penalty,
            eos_token_id=eos_id,
        )
        dt = max(1e-4, time.perf_counter() - t0)
        new_ids = out[0, len(ids):].tolist()
        cont = tokenizer.decode(new_ids, skip_special_tokens=True)
        print(f"\n{prompt}{cont}")
        print(f"  [续写 {len(new_ids)} tok | {len(new_ids)/dt:.1f} tok/s]")


def run_interactive_chat(
    model: ThymiModel,
    tokenizer: Tokenizer,
    device: str,
    mode: str = "think",
    system_prompt: str = "",
    use_think_template: bool = True,
    max_new_tokens: int = 512,
    max_think_tokens: int = 256,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    no_stream: bool = False,
) -> None:
    history: list[dict] = []
    print("=" * 70)
    print(f"🌿 欢迎使用 Thymi-2 双模思考对话终端 | device={device} | mode={mode}")
    print("   指令: /think 慢思考 | /fast 快答 | /budget N 思考上限 | /temp T 温度")
    print("         /system 设定 | /clear 清空历史 | /status 状态 | /quit 退出")
    print("=" * 70)

    while True:
        try:
            user_input = input(f"\n👤 你 [{mode}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        if not user_input:
            continue

        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""
            if cmd in ("/quit", "/exit"):
                print("再见！")
                break
            if cmd == "/think":
                mode = "think"
                print("✅ 已切换为【慢思考】模式（先在 <think> 中推理再作答）。")
            elif cmd == "/fast":
                mode = "fast"
                print("✅ 已切换为【快答】模式（跳过思考直接回复）。")
            elif cmd == "/clear":
                history.clear()
                print("🧹 已清空多轮对话历史。")
            elif cmd == "/budget":
                try:
                    val = int(arg)
                    assert val > 0
                    max_think_tokens = val
                    print(f"✅ 思考预算硬刹车已设为 {max_think_tokens} tokens。")
                except Exception:
                    print("⚠️ 用法：/budget 256（须为正整数）")
            elif cmd == "/temp":
                try:
                    val = float(arg)
                    assert val >= 0.0
                    temperature = val
                    print(f"✅ 采样温度已设为 {temperature}（0 为贪心确定性输出）。")
                except Exception:
                    print("⚠️ 用法：/temp 0.7（须为 >= 0 的小数）")
            elif cmd == "/system":
                system_prompt = arg
                print(f"✅ 系统提示词已更新为：{system_prompt!r}" if system_prompt else "✅ 已清空系统提示词。")
            elif cmd == "/status":
                prompt_str = build_chat_prompt(history, mode=mode, system_prompt=system_prompt, use_think_template=use_think_template)
                cur_toks = len(tokenizer.encode(prompt_str).ids)
                print(
                    f"📌 模式={mode} | 思考预算={max_think_tokens} | 最大新词={max_new_tokens} | "
                    f"temp={temperature} top_k={top_k} top_p={top_p} rep={repetition_penalty}\n"
                    f"   历史轮数={len(history)//2} | 当前提示约 {cur_toks}/{model.config.max_seq_len} tok"
                )
            else:
                print(f"⚠️ 未知指令：{cmd}（可用 /think /fast /budget /temp /system /clear /status /quit）")
            continue

        history.append({"role": "user", "content": user_input})
        if no_stream:
            res = generate_reply(
                model, tokenizer, history, mode=mode, system_prompt=system_prompt,
                use_think_template=use_think_template, max_new_tokens=max_new_tokens,
                max_think_tokens=max_think_tokens, temperature=temperature,
                top_k=top_k, top_p=top_p, repetition_penalty=repetition_penalty, device=device,
            )
            if mode == "think" and res["thinking"]:
                print(f"\n💭 [思考过程] ({res['think_tokens']} tok)\n{res['thinking']}\n")
            print(f"🤖 Thymi-2: {res['answer']}")
        else:
            res = stream_reply(
                model, tokenizer, history, mode=mode, system_prompt=system_prompt,
                use_think_template=use_think_template, max_new_tokens=max_new_tokens,
                max_think_tokens=max_think_tokens, temperature=temperature,
                top_k=top_k, top_p=top_p, repetition_penalty=repetition_penalty, device=device,
            )

        history = list(res["trimmed_history"]) + [{"role": "assistant", "content": res["answer"]}]
        think_info = f"think={res['think_tokens']}tok({'闭合' if res['think_closed'] else '硬刹/截断'}) | " if mode == "think" else ""
        print(
            f"  [{think_info}ans={res['answer_tokens']}tok | "
            f"{res['tok_per_s']:.1f} tok/s | {res['elapsed_s']:.2f}s]"
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Thymi-2 双模思考对话终端 & 固定 25 题评测工具")
    parser.add_argument("--ckpt", type=str, required=True, help="模型权重路径（支持 .pth 与 .pt 断点）")
    parser.add_argument("--tokenizer", type=str, default="tokenizer/tokenizer.json")
    parser.add_argument("--device", type=str, default="auto", help="auto / cuda / cpu")
    parser.add_argument("--mode", type=str, default="think", choices=["think", "fast", "plain"], help="对话默认模式")
    parser.add_argument("--base", action="store_true", help="纯预训练底座续写模式（无对话模板）")
    parser.add_argument("--system", type=str, default="", help="可选系统提示词")
    parser.add_argument("--no-think-template", action="store_true", help="关闭快答空 <think> 模板")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-think-tokens", type=int, default=256, help="慢思考思考预算硬刹车（token 数）")
    parser.add_argument("--temperature", type=float, default=None, help="采样温度（对话默认 0.7，评测默认 0.0 贪心）")
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--no-stream", action="store_true", help="关闭逐字流式打印")
    parser.add_argument("--eval-suite", action="store_true", help="运行内置 25 题固定统一考卷并导出成绩单")
    parser.add_argument("--eval-mode", type=str, default="auto", choices=["auto", "think", "fast", "plain"])
    parser.add_argument("--eval-out", type=str, default="logs/eval_report", help="评测成绩单输出前缀（生成 .json 与 .md）")
    return parser.parse_args()


def main():
    args = parse_args()
    device = resolve_device(args.device)
    print(f"📖 加载分词器：{args.tokenizer}", flush=True)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    print(f"⚙️ 加载模型权重：{args.ckpt} -> {device}", flush=True)
    model, cfg = load_thymi_checkpoint(args.ckpt, device=device)
    print(
        f"✅ Thymi-2 就绪 | 参数量={model.count_parameters()/1e6:.2f}M | "
        f"layers={cfg.n_layers} dim={cfg.dim} seq={cfg.max_seq_len}",
        flush=True,
    )

    if args.eval_suite:
        eval_temp = 0.0 if args.temperature is None else args.temperature
        run_eval_suite(
            model, tokenizer, out_prefix=args.eval_out, device=device,
            mode_override=args.eval_mode, system_prompt=args.system,
            use_think_template=(not args.no_think_template),
            max_new_tokens=args.max_new_tokens, max_think_tokens=args.max_think_tokens,
            temperature=eval_temp, top_k=args.top_k, top_p=args.top_p,
            repetition_penalty=args.repetition_penalty, ckpt_label=args.ckpt,
        )
        return

    chat_temp = 0.7 if args.temperature is None else args.temperature
    if args.base:
        run_base_continuation(
            model, tokenizer, device=device, max_new_tokens=args.max_new_tokens,
            temperature=chat_temp, top_k=args.top_k, top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )
        return

    run_interactive_chat(
        model, tokenizer, device=device, mode=args.mode, system_prompt=args.system,
        use_think_template=(not args.no_think_template),
        max_new_tokens=args.max_new_tokens, max_think_tokens=args.max_think_tokens,
        temperature=chat_temp, top_k=args.top_k, top_p=args.top_p,
        repetition_penalty=args.repetition_penalty, no_stream=args.no_stream,
    )


if __name__ == "__main__":
    main()
