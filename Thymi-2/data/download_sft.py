import argparse
import hashlib
import json
import os
import random
import re
import time
import urllib.request

# 1. 绝不允许出现在原始文本中的 8 个控制符（防止破坏 ChatML 与 <think> 对话边界）
FORBIDDEN_CONTROL_TOKENS = (
    "<pad>", "<unk>", "<|bos|>", "<|eos|>",
    "<|im_start|>", "<|im_end|>", "<think>", "</think>",
)

# 2. 精准拦截“自称别家模型 / 老式 AI 拒答套话”（不误杀正常科普里的 GPT/DeepSeek 讨论）
IDENTITY_PATTERNS = re.compile(
    r"(我是\s*(?:chatgpt|gpt|openai|claude|deepseek|通义千问|qwen|文心|豆包|kimi|讯飞星火|智谱|百川|零一万物|一个人工智能|一名人工智能)"
    r"|由\s*(?:openai|anthropic|深度求索|阿里云|百度|字节|月之暗面|智谱|google|meta)\s*(?:开发|研发|训练|创建|打造)"
    r"|作为(?:一个|一名)?\s*(?:大型)?(?:人工智能|ai)\s*(?:语言模型|助手|模型)"
    r"|as an ai language model)",
    re.IGNORECASE,
)

# 3. 拦截异常复读垃圾（排除空白与 Markdown 分割线符号，避免误杀表格/代码）
REPEAT_PATTERN = re.compile(r"([^\s\-=_|*#~`]{3,20})\1{5,}")

# 4. 外部 4 大公开数据源的默认占比（剩余 ~1% 由内置 Thymi-2 自我认知与诚实样本补齐）
SOURCE_RATIOS = {
    "r1_think": 0.35,   # Congliu/Chinese-DeepSeek-R1-Distill-data-110k（慢思考）
    "smoltalk": 0.45,   # opencsg/smoltalk-chinese 10 个精选多轮分片（快答）
    "coig_cqia": 0.15,  # m-a-p/COIG-CQIA 11 个简体人类校验子集（快答）
    "magpie_zh": 0.04,  # Magpie-Align/Magpie-Qwen2-Pro-200K-Chinese 精筛（快答）
}

# opencsg/smoltalk-chinese 内部 10 个精选能力分片（合计 1.0，每片货源都远大于配额）
SMOLTALK_SUBSETS = [
    ("everyday.parquet", 0.12),            # 原生多轮日常闲聊
    ("advice-seeking.parquet", 0.10),      # 3 轮实用建议
    ("information-seeking.parquet", 0.12), # 知识问答
    ("format-constrain.parquet", 0.14),    # 严格字数/格式服从（治话痨）
    ("summary.parquet", 0.10),             # 文本总结
    ("creative-writing.parquet", 0.10),    # 中文写作
    ("coding.parquet", 0.12),              # 代码编程
    ("math23k_zh_fixed.parquet", 0.10),    # 中小学中文数学应用题（120M 甜点难度）
    ("reasoning.parquet", 0.07),           # 快速逻辑分析
    ("safe.parquet", 0.03),                # 合理安全边界
]

# m-a-p/COIG-CQIA 精选 11 个简体非财报子集（避开超长财报 finance 与繁体 chinese_traditional）
COIG_SUBSETS = (
    "zhihu", "douban", "exam", "coig_pc", "wiki", "wikihow",
    "xhs", "human_value", "logi_qa", "ruozhiba", "segmentfault",
)

ROLE_MAP = {
    "system": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "bot": "assistant",
}


def has_bad_text(text: str, check_identity: bool = False) -> bool:
    """检查单段文本是否含特殊控制符注入、极端复读或身份串台套话"""
    if not isinstance(text, str):
        return True
    for tok in FORBIDDEN_CONTROL_TOKENS:
        if tok in text:
            return True
    if REPEAT_PATTERN.search(text):
        return True
    if check_identity and IDENTITY_PATTERNS.search(text):
        return True
    return False


def normalize_and_validate_turns(
    raw_turns: list[dict],
    require_thinking: bool = False,
    max_chars: int = 8000,
) -> list[dict] | None:
    """
    将任意来源的对话列表统一清洗为 SFTDataset 标准格式：
      [{"role": "user"|"assistant"|"system", "content": "...", ("thinking": "...")}]
    严格要求：开头最多 1 条 system，随后 user/assistant 严格交替并以 assistant 结尾。
    """
    if not isinstance(raw_turns, list) or len(raw_turns) < 2:
        return None

    cleaned: list[dict] = []
    total_chars = 0
    has_nonempty_think = False

    for idx, turn in enumerate(raw_turns):
        if not isinstance(turn, dict):
            return None
        raw_role = str(turn.get("role") or turn.get("from") or "").strip().lower()
        role = ROLE_MAP.get(raw_role)
        if role is None:
            return None

        raw_content = turn.get("content") if "content" in turn else turn.get("value")
        if not isinstance(raw_content, str):
            return None
        content = raw_content.replace("\r\n", "\n").strip()

        raw_thinking = turn.get("thinking")
        thinking = raw_thinking.replace("\r\n", "\n").strip() if isinstance(raw_thinking, str) else ""

        if role == "system":
            if idx != 0 or not content or has_bad_text(content, check_identity=True):
                return None
            cleaned.append({"role": "system", "content": content})
            total_chars += len(content)
            continue

        # 校验严格交替：首条非 system 必须是 user，之后 user/assistant 交替
        expected_role = "user" if (not cleaned or cleaned[-1]["role"] in ("system", "assistant")) else "assistant"
        if role != expected_role:
            return None

        if role == "user":
            if len(content) < 2 or has_bad_text(content, check_identity=False):
                return None
            cleaned.append({"role": "user", "content": content})
            total_chars += len(content)
        else:
            if len(content) < 2 or has_bad_text(content, check_identity=True):
                return None
            if thinking:
                if has_bad_text(thinking, check_identity=True):
                    return None
                if len(thinking) >= 20:
                    has_nonempty_think = True
                cleaned.append({"role": "assistant", "thinking": thinking, "content": content})
                total_chars += len(thinking) + len(content)
            else:
                cleaned.append({"role": "assistant", "content": content})
                total_chars += len(content)

        if total_chars > max_chars:
            return None

    # 必须至少有一轮完整问答，且最后一条必须是 assistant
    if len(cleaned) < 2 or cleaned[-1]["role"] != "assistant":
        return None
    if require_thinking and not has_nonempty_think:
        return None
    return cleaned


def make_dedup_key(turns: list[dict]) -> str:
    """按首轮用户提问生成归一化 MD5 去重键（防跨源撞题与 train/val 泄露）"""
    first_user = next((t["content"] for t in turns if t["role"] == "user"), "")
    norm = re.sub(r"[\s\W_]+", "", first_user.lower())
    # 若全为标点/非字母数字（罕见），退回原始去空白文本防误撞
    key_src = norm if norm else first_user.strip().lower()
    return hashlib.md5(key_src.encode("utf-8")).hexdigest()

# ==================== 积木 2：专属 Thymi-2 身份/诚实样本 + 本地专业课接口 ====================

_IDENTITY_FAST_PAIRS = [
    (
        [
            "你好，你是谁？", "介绍一下你自己吧", "请问你叫什么名字？",
            "你是什么模型？", "嗨，先做个自我介绍吧", "你是哪款 AI 助手？",
        ],
        [
            "你好！我是 Thymi-2，一个轻量级中文大语言模型。名字取自“苔花如米小，也学牡丹开”，虽然体型小巧，但我会认真陪你聊天、解答问题和整理思路。",
            "你好呀，我叫 Thymi-2，是一款约 1.21 亿参数的中文对话与思考模型。我支持快速回答，也可以在需要时先打草稿再给出结论，有什么我可以帮你的？",
            "我是 Thymi-2，一款从零预训练的轻量中文语言模型。受“苔花如米小，也学牡丹开”启发，我专注于用精巧的体积提供清晰、诚实的中文问答与基础推理帮助。",
        ],
    ),
    (
        [
            "你的名字 Thymi 是什么意思？", "为什么你叫 Thymi-2？",
            "Thymi-2 这个名字有什么寓意吗？", "解释一下你的名字来源吧",
        ],
        [
            "我的名字 Thymi 寄托着“苔花如米小，也学牡丹开”的寓意，代表小参数模型也能认真绽放光彩；后缀“-2”表示我是第二代全面升级后的架构版本。",
            "Thymi 呼应古诗“苔花如米小，也学牡丹开”——虽然我只有约 1.21 亿参数，不像千亿大模型那么庞大，但依然努力把每一次回答写得清晰、真诚、有条理。",
        ],
    ),
    (
        [
            "你是 ChatGPT 吗？", "你是不是 OpenAI 开发的？", "你是 DeepSeek 吗？",
            "你是通义千问还是豆包？", "你是由大厂研发的模型吗？",
        ],
        [
            "不是哦，我叫 Thymi-2，是一款独立从零训练的轻量级中文语言模型，和 ChatGPT、DeepSeek 或其他商业大模型都没有关系。",
            "不是的，我是 Thymi-2（约 1.21 亿参数），一个精巧的中文对话与思考模型，并非 OpenAI、深度求索或任何商业大厂的产品。",
        ],
    ),
    (
        [
            "你有多大？参数量是多少？", "简单说说你的模型结构和特点吧",
            "你和那些几百亿参数的大模型有什么区别？",
        ],
        [
            "我的参数量约 1.21 亿（120.94M），采用现代 Decoder-only Transformer 架构（含 GQA、SwiGLU、RoPE、QK-Norm），支持 2048 上下文和快答/慢思考双模式。相比百亿大模型，我体积小、响应快，但在极冷门知识或超复杂推理上会有局限。",
            "我是约 1.21 亿参数的轻量中文模型 Thymi-2，架构精简但五脏俱全，支持快答与慢思考切换。因为容量有限，我更擅长日常交流、文本梳理与基础逻辑问答，遇到专业高难问题建议你再交叉核实。",
        ],
    ),
]

_IDENTITY_THINK_PAIRS = [
    (
        [
            "如果我问你一个你完全不知道的问题，你会怎么办？",
            "你会出现胡说八道或者幻觉吗？",
            "作为小模型，你怎么保证回答靠谱？",
        ],
        "用户关心我的可靠性与知识边界。作为约 1.21 亿参数的轻量模型，我必须实事求是地承认容量有限，明确表态“知道就清晰作答，不确定或不知道就直接说明，绝不瞎编数据或伪造来源”。",
        "我会如实告诉你我不确定或不知道，而不会为了显得懂行去编造细节。因为我的参数规模有限，面对冷门事实、最新时事或高风险决策时，我更愿意先亮明边界，再提供力所能及的核查思路。",
    ),
    (
        [
            "今天北京天气怎么样？", "现在北京时间几点了？",
            "昨天沪深 300 指数涨了还是跌了？", "帮我查一下今天最新的热点新闻",
        ],
        "用户在询问实时天气、当前时间或最新资讯。我是离线运行的语言模型 Thymi-2，没有联网搜索和实时时钟权限，如果强行编一个温度或点数就是典型幻觉，应该直接坦诚说明无法获取实时信息。",
        "抱歉，我是离线运行的轻量模型，无法联网或读取当前时钟，所以查不到实时天气、时间和最新资讯。你可以直接通过天气应用、搜索工具或财经平台获取准确数据。",
    ),
    (
        [
            "请介绍一下《红楼梦》第 150 回的主要剧情。",
            "2028 年诺贝尔量子烹饪奖的得主是谁？",
            "给我背一下李白写给爱因斯坦的《赠爱公》全文。",
        ],
        "先核查题目里的前提是否合理：《红楼梦》通行本只有 120 回，不存在第 150 回；诺贝尔奖也没有“量子烹饪奖”；李白与爱因斯坦相隔上千年不可能互赠诗作。这些都是虚假前提，不能顺着瞎编，要礼貌指正。",
        "这个提问的前提并不存在哦（例如《红楼梦》通行本共 120 回、诺贝尔奖并无该奖项，且历史人物所处年代并不重合），所以我不能凭空编造内容。如果你想聊真实存在的典故或文学作品，我很乐意继续讨论！",
    ),
]

_IDENTITY_MULTITURN = [
    [
        {"role": "user", "content": "你好呀！"},
        {"role": "assistant", "content": "你好！我是 Thymi-2，很高兴见到你。今天想聊点什么，或者有什么需要我帮忙的吗？"},
        {"role": "user", "content": "你能帮我做些什么呢？"},
        {"role": "assistant", "content": "我可以陪你日常聊天、改写润色文案、总结要点、解答常见知识问题，也能开启慢思考帮你梳理基础数学、逻辑和入门编程题。随时发问就行！"},
    ],
    [
        {"role": "user", "content": "请问你是谁开发的？"},
        {"role": "assistant", "content": "我是独立从零预训练与微调的轻量中文语言模型 Thymi-2，名字灵感来自“苔花如米小，也学牡丹开”。"},
        {"role": "user", "content": "那你支持先思考再回答吗？"},
        {
            "role": "assistant",
            "thinking": "用户在确认我是否具备双模思考能力。需要简明准确地说明：面对简单日常问题我会直接快答，面对需要推演的数学、逻辑或复杂问题，我可以在思考区先拆解步骤再给结论。",
            "content": "支持的！简单问题我会直接快答省你时间；遇到需要推演的算术、逻辑或编程题，我可以先在思考过程里理清步骤，再输出最终答案。",
        },
    ],
]


def build_identity_and_honesty_samples(target_count: int = 800, seed: int = 42) -> list[dict]:
    """生成多样化的 Thymi-2 自我认知与诚实防幻觉双模样本（全部经清洗校验）"""
    if target_count <= 0:
        return []
    rng = random.Random(seed)
    pool: list[list[dict]] = []

    # 1. 快答身份与误认澄清组合
    for qs, ans_list in _IDENTITY_FAST_PAIRS:
        for q in qs:
            for a in ans_list:
                turns = normalize_and_validate_turns([
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ])
                if turns is not None:
                    pool.append(turns)

    # 2. 慢思考诚实边界与反虚构陷阱组合
    for qs, think, ans in _IDENTITY_THINK_PAIRS:
        for q in qs:
            turns = normalize_and_validate_turns(
                [
                    {"role": "user", "content": q},
                    {"role": "assistant", "thinking": think, "content": ans},
                ],
                require_thinking=True,
            )
            if turns is not None:
                pool.append(turns)

    # 3. 多轮连贯示范
    for raw_mt in _IDENTITY_MULTITURN:
        turns = normalize_and_validate_turns(raw_mt)
        if turns is not None:
            pool.append(turns)

    if not pool:
        return []

    # 轻度打乱并按配额采样（避免对单一模板过度死背，自然轮询补齐至 target_count）
    out: list[dict] = []
    while len(out) < target_count:
        batch = list(pool)
        rng.shuffle(batch)
        for turns in batch:
            out.append({"conversations": turns, "source": "thymi_identity"})
            if len(out) >= target_count:
                break
    return out


def load_extra_sft(path: str, max_chars: int = 8000) -> list[dict]:
    """
    读取本地自定义 SFT JSONL（预留给专业课笔记/自制问答卡片）：
    兼容 conversations / messages / (instruction+input+output) / (question+answer) 四种常见写法。
    """
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"未找到自定义 SFT 文件：{path}")
    records: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            raw_turns = None
            if isinstance(row.get("conversations"), list):
                raw_turns = row["conversations"]
            elif isinstance(row.get("messages"), list):
                raw_turns = row["messages"]
            elif "instruction" in row and "output" in row:
                inst = str(row.get("instruction") or "").strip()
                inp = str(row.get("input") or "").strip()
                user_q = f"{inst}\n{inp}".strip() if inp else inst
                asst = {"role": "assistant", "content": str(row.get("output") or "")}
                if row.get("thinking"):
                    asst["thinking"] = str(row["thinking"])
                raw_turns = [{"role": "user", "content": user_q}, asst]
            elif "question" in row and "answer" in row:
                asst = {"role": "assistant", "content": str(row.get("answer") or "")}
                if row.get("thinking"):
                    asst["thinking"] = str(row["thinking"])
                raw_turns = [{"role": "user", "content": str(row.get("question") or "")}, asst]

            if raw_turns is None:
                continue
            turns = normalize_and_validate_turns(raw_turns, max_chars=max_chars)
            if turns is not None:
                records.append({"conversations": turns, "source": "extra_sft"})
    return records

# ==================== 积木 3：4 大 HF 源解析器 + 流式拉取器 ====================


def _get_hf_headers() -> dict:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        return {}
    if not tok.isascii():
        print("[警告] 检测到 HF_TOKEN 含非 ASCII 字符，已自动忽略并以匿名模式拉取。", flush=True)
        return {}
    return {"Authorization": f"Bearer {tok}"}


def parse_r1_row(row: dict, min_score: int = 8, max_chars: int = 7500) -> list[dict] | None:
    """解析 Congliu/Chinese-DeepSeek-R1-Distill-data-110k（慢思考核心）"""
    score = row.get("score")
    if score is not None:
        try:
            if float(score) < min_score:
                return None
        except (TypeError, ValueError):
            pass

    # 利用自带 token 统计先光速剔除超大长文（精确 32k 分词限长由积木 4 把关）
    p_len = row.get("prompt_tokens_len") or 0
    r_len = row.get("reasoning_content_tokens_len") or 0
    c_len = row.get("content_tokens_len") or 0
    if (p_len + r_len + c_len) > 2100:
        return None

    user_q = row.get("input")
    think = row.get("reasoning_content")
    ans = row.get("content")
    if not (isinstance(user_q, str) and isinstance(think, str) and isinstance(ans, str)):
        return None

    return normalize_and_validate_turns(
        [
            {"role": "user", "content": user_q},
            {"role": "assistant", "thinking": think, "content": ans},
        ],
        require_thinking=True,
        max_chars=max_chars,
    )


def parse_smoltalk_row(row: dict, min_score: int = 3, max_chars: int = 7500) -> list[dict] | None:
    """解析 opencsg/smoltalk-chinese（原生多轮快答全能）"""
    score = row.get("score")
    if score is not None:
        try:
            if float(score) < min_score:
                return None
        except (TypeError, ValueError):
            pass

    raw_turns = row.get("conversations") or row.get("messages")
    if not isinstance(raw_turns, list):
        return None
    return normalize_and_validate_turns(raw_turns, require_thinking=False, max_chars=max_chars)


def parse_coig_row(row: dict, max_chars: int = 7500) -> list[dict] | None:
    """解析 m-a-p/COIG-CQIA（人类校验地道中文，去 AI 味）"""
    inst = str(row.get("instruction") or "").strip()
    inp = str(row.get("input") or "").strip()
    out = str(row.get("output") or "").strip()
    user_q = f"{inst}\n{inp}".strip() if inp else inst
    if not user_q or not out:
        return None
    return normalize_and_validate_turns(
        [
            {"role": "user", "content": user_q},
            {"role": "assistant", "content": out},
        ],
        require_thinking=False,
        max_chars=max_chars,
    )


def parse_magpie_row(row: dict, max_chars: int = 7500) -> list[dict] | None:
    """解析 Magpie-Align/Magpie-Qwen2-Pro-200K-Chinese（强制安全 + 高质双筛）"""
    guard = str(row.get("llama_guard_2") or "").strip().lower()
    if guard != "safe":
        return None
    lang = str(row.get("language") or "zh").strip().lower()
    if lang and lang != "zh":
        return None
    qual = str(row.get("input_quality") or "").strip().lower()
    if qual not in ("good", "excellent"):
        return None

    raw_turns = row.get("conversations")
    if not isinstance(raw_turns, list) or len(raw_turns) < 2:
        raw_turns = [
            {"role": "user", "content": str(row.get("instruction") or "")},
            {"role": "assistant", "content": str(row.get("response") or "")},
        ]
    return normalize_and_validate_turns(raw_turns, require_thinking=False, max_chars=max_chars)


def _iter_hf_streaming(repo: str, config: str | None = None, seed: int = 42, max_retries: int = 6):
    """带指数退避重试的 Hugging Face 流式迭代器"""
    from datasets import load_dataset

    tok = os.environ.get("HF_TOKEN", "").strip()
    token_arg = tok if (tok and tok.isascii()) else False
    yielded = 0
    retries = 0
    while True:
        try:
            if config is not None:
                ds = load_dataset(repo, config, split="train", streaming=True, token=token_arg)
            else:
                ds = load_dataset(repo, split="train", streaming=True, token=token_arg)
            ds = ds.shuffle(seed=seed, buffer_size=256)
            for idx, row in enumerate(ds):
                if idx < yielded:
                    continue
                yielded += 1
                retries = 0
                yield row
            return
        except Exception as e:
            retries += 1
            if retries > max_retries:
                print(f"  [警告] {repo} ({config}) 重试 {max_retries} 次失败，跳过剩余 ({e})", flush=True)
                return
            wait_s = min(30.0, 2.0 * (2 ** (retries - 1)))
            print(f"  [重试 {retries}/{max_retries}] {repo} ({config}) 连接波动，{wait_s:.0f}s 后继续...", flush=True)
            time.sleep(wait_s)


def _iter_smoltalk_parquet(fname: str, seed: int = 42, max_retries: int = 6):
    """直读 opencsg/smoltalk-chinese 指定能力分片（避开官方 default 单文件配置坑）"""
    import fsspec
    import pyarrow.parquet as pq

    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{endpoint}/datasets/opencsg/smoltalk-chinese/resolve/main/{fname}"
    headers = _get_hf_headers()
    open_kw = {"headers": headers} if headers else {}

    for attempt in range(1, max_retries + 1):
        try:
            rows = []
            with fsspec.open(url, "rb", **open_kw) as f:
                pf = pq.ParquetFile(f)
                avail = set(pf.schema_arrow.names)
                cols = [c for c in ("conversations", "messages", "score") if c in avail]
                for batch in pf.iter_batches(batch_size=512, columns=cols):
                    py_cols = {c: batch.column(i).to_pylist() for i, c in enumerate(cols)}
                    n = len(next(iter(py_cols.values())))
                    for i in range(n):
                        rows.append({c: py_cols[c][i] for c in cols})
            random.Random(seed).shuffle(rows)
            yield from rows
            return
        except Exception as e:
            if attempt >= max_retries:
                print(f"  [警告] smoltalk/{fname} 读取失败，跳过 ({e})", flush=True)
                return
            wait_s = min(30.0, 2.0 * (2 ** (attempt - 1)))
            print(f"  [重试 {attempt}/{max_retries}] smoltalk/{fname} 波动，{wait_s:.0f}s 后重试...", flush=True)
            time.sleep(wait_s)


def iter_r1_stream(seed: int = 42, min_score: int = 8, max_chars: int = 7500):
    for row in _iter_hf_streaming("Congliu/Chinese-DeepSeek-R1-Distill-data-110k", seed=seed):
        turns = parse_r1_row(row, min_score=min_score, max_chars=max_chars)
        if turns is not None:
            yield turns


def iter_smoltalk_streams(seed: int = 42, min_score: int = 3, max_chars: int = 7500) -> list[tuple[str, float, object]]:
    """返回 10 个精选能力分片的 (分片名, 内部占比, 对话生成器) 列表"""
    def _gen(fname: str, sub_seed: int):
        for row in _iter_smoltalk_parquet(fname, seed=sub_seed):
            turns = parse_smoltalk_row(row, min_score=min_score, max_chars=max_chars)
            if turns is not None:
                yield turns

    return [(fname, ratio, _gen(fname, seed + i * 17)) for i, (fname, ratio) in enumerate(SMOLTALK_SUBSETS)]


def iter_coig_stream(seed: int = 42, max_chars: int = 7500):
    """按轮询方式均衡抽遍 COIG-CQIA 11 个简体人类子集（小集耗尽自动顺延大集）"""
    iters = [
        _iter_hf_streaming("m-a-p/COIG-CQIA", config=sub, seed=seed + i * 13)
        for i, sub in enumerate(COIG_SUBSETS)
    ]
    active = list(range(len(iters)))
    while active:
        next_active = []
        for idx in active:
            try:
                row = next(iters[idx])
                next_active.append(idx)
                turns = parse_coig_row(row, max_chars=max_chars)
                if turns is not None:
                    yield turns
            except StopIteration:
                continue
        active = next_active


def iter_magpie_stream(seed: int = 42, max_chars: int = 7500):
    for row in _iter_hf_streaming("Magpie-Align/Magpie-Qwen2-Pro-200K-Chinese", seed=seed):
        turns = parse_magpie_row(row, max_chars=max_chars)
        if turns is not None:
            yield turns

# ==================== 积木 4：真分词器严筛 + 零泄露分层切分 + CLI ====================


def count_sft_tokens(turns: list[dict], tokenizer, use_think_template: bool = True) -> int:
    """与 SFTDataset._encode_conversations 逐 token 对齐的真实长度统计"""
    if tokenizer is None:
        raw_chars = sum(len(t["content"]) + len(t.get("thinking", "")) for t in turns)
        return raw_chars // 2 + 24 * len(turns)

    nl_len = len(tokenizer.encode("\n").ids)
    total = 0
    for turn in turns:
        role = turn["role"]
        content = turn["content"]
        if role == "assistant":
            thinking = turn.get("thinking") or ""
            if thinking:
                body = f"<think>\n{thinking}\n</think>\n{content}<|im_end|>"
            elif use_think_template:
                body = f"<think>\n\n</think>\n{content}<|im_end|>"
            else:
                body = f"{content}<|im_end|>"
            total += len(tokenizer.encode(f"<|im_start|>assistant\n{body}").ids) + nl_len
        else:
            total += len(tokenizer.encode(f"<|im_start|>{role}\n{content}<|im_end|>\n").ids)
    return total


def has_thinking_turn(turns: list[dict]) -> bool:
    return any(t["role"] == "assistant" and bool(t.get("thinking")) for t in turns)


def is_multi_turn(turns: list[dict]) -> bool:
    return sum(1 for t in turns if t["role"] == "assistant") >= 2


def collect_from_stream(
    stream,
    target: int,
    seen_keys: set[str],
    tokenizer,
    max_length: int,
    source_name: str,
    use_think_template: bool = True,
    dedup: bool = True,
    log_every: int = 5000,
) -> tuple[list[dict], dict]:
    """从单个标准化流中按配额拉取，严格执行首问去重 + 真分词器 <= max_length 过滤"""
    records: list[dict] = []
    stats = {"kept": 0, "dropped_dup": 0, "dropped_too_long": 0, "tokens": 0}
    if target <= 0:
        return records, stats

    t0 = time.time()
    for turns in stream:
        if dedup:
            key = make_dedup_key(turns)
            if key in seen_keys:
                stats["dropped_dup"] += 1
                continue
        else:
            key = None

        n_tok = count_sft_tokens(turns, tokenizer, use_think_template=use_think_template)
        if n_tok > max_length:
            stats["dropped_too_long"] += 1
            continue

        if key is not None:
            seen_keys.add(key)
        records.append({"conversations": turns, "source": source_name, "tokens": n_tok})
        stats["kept"] += 1
        stats["tokens"] += n_tok

        if log_every > 0 and stats["kept"] % log_every == 0:
            print(
                f"  [{source_name}] {stats['kept']:,}/{target:,} 条 | "
                f"去重丢弃={stats['dropped_dup']:,} 超长丢弃={stats['dropped_too_long']:,} | "
                f"{time.time() - t0:.1f}s",
                flush=True,
            )
        if stats["kept"] >= target:
            break

    print(
        f"  ✅ [{source_name}] 收集完成：{stats['kept']:,}/{target:,} 条 "
        f"(去重-{stats['dropped_dup']:,}, 超长-{stats['dropped_too_long']:,}, 耗时 {time.time() - t0:.1f}s)",
        flush=True,
    )
    return records, stats


def _atomic_write_jsonl(records: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps({"conversations": rec["conversations"]}, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise


def _split_bucket_zero_leak(records: list[dict], val_ratio: float, rng: random.Random) -> tuple[list[dict], list[dict]]:
    """按首问去重键分组切分 train/val，确保同一提问（即便在身份模板内）绝不跨集泄露"""
    if not records or val_ratio <= 0.0:
        return list(records), []

    groups: dict[str, list[dict]] = {}
    for rec in records:
        k = make_dedup_key(rec["conversations"])
        groups.setdefault(k, []).append(rec)

    keys = list(groups.keys())
    rng.shuffle(keys)
    n_val_groups = int(round(len(keys) * val_ratio))
    if len(keys) >= 5 and n_val_groups == 0:
        n_val_groups = 1
    # 至少保留 1 组给训练集
    n_val_groups = min(n_val_groups, max(0, len(keys) - 1))

    val_recs: list[dict] = []
    train_recs: list[dict] = []
    for i, k in enumerate(keys):
        if i < n_val_groups:
            # 验证集每个唯一问句最多放 1 条，避免验证分被重复模板虚拉
            val_recs.append(groups[k][0])
        else:
            train_recs.extend(groups[k])
    return train_recs, val_recs


def build_sft_dataset(
    tokenizer,
    out_train: str,
    out_val: str,
    target_samples: int = 100_000,
    val_ratio: float = 0.02,
    max_length: int = 2048,
    identity_samples: int = 800,
    r1_min_score: int = 8,
    smoltalk_min_score: int = 3,
    extra_sft_path: str = "",
    use_think_template: bool = True,
    seed: int = 42,
    streams_override: dict | None = None,
) -> dict:
    """全链路构建现代双模思考 SFT 训练集、零泄露验证集及元信息报告"""
    t_all = time.time()
    rng = random.Random(seed)
    seen_keys: set[str] = set()
    buckets: dict[str, list[dict]] = {}
    filter_stats: dict[str, dict] = {}

    # 1. 专属 Thymi-2 自我认知 & 诚实防幻觉样本（先入池并注册去重键，优先护航身份纯度）
    id_raw = build_identity_and_honesty_samples(target_count=identity_samples, seed=seed)
    id_kept: list[dict] = []
    id_toks = 0
    for rec in id_raw:
        n_tok = count_sft_tokens(rec["conversations"], tokenizer, use_think_template=use_think_template)
        if n_tok <= max_length:
            rec["tokens"] = n_tok
            id_kept.append(rec)
            id_toks += n_tok
            seen_keys.add(make_dedup_key(rec["conversations"]))
    buckets["thymi_identity"] = id_kept
    filter_stats["thymi_identity"] = {"kept": len(id_kept), "dropped_dup": 0, "dropped_too_long": len(id_raw) - len(id_kept), "tokens": id_toks}

    # 2. 可选：本地自定义专业课 / 私货 JSONL（高优先级无损合入）
    if extra_sft_path:
        extra_raw = load_extra_sft(extra_sft_path)
        extra_recs, extra_st = collect_from_stream(
            (r["conversations"] for r in extra_raw),
            target=len(extra_raw),
            seen_keys=seen_keys,
            tokenizer=tokenizer,
            max_length=max_length,
            source_name="extra_sft",
            use_think_template=use_think_template,
            log_every=0,
        )
        buckets["extra_sft"] = extra_recs
        filter_stats["extra_sft"] = extra_st

    # 3. 按配方比例计算 4 大外部数据源配额
    ext_budget = max(0, target_samples - len(id_kept))
    ratio_sum = sum(SOURCE_RATIOS.values())
    quotas = {k: int(round(ext_budget * (v / ratio_sum))) for k, v in SOURCE_RATIOS.items()}

    # 3A. 慢思考核心（R1-Distill-110k）
    r1_stream = streams_override["r1_think"] if streams_override and "r1_think" in streams_override else iter_r1_stream(seed=seed, min_score=r1_min_score)
    buckets["r1_think"], filter_stats["r1_think"] = collect_from_stream(
        r1_stream, quotas["r1_think"], seen_keys, tokenizer, max_length, "r1_think", use_think_template=use_think_template
    )

    # 3B. 现代中文多轮全能（opencsg/smoltalk-chinese 10 精选能力分片）
    smol_target = quotas["smoltalk"]
    if streams_override and "smoltalk" in streams_override:
        buckets["smoltalk"], filter_stats["smoltalk"] = collect_from_stream(
            streams_override["smoltalk"], smol_target, seen_keys, tokenizer, max_length, "smoltalk", use_think_template=use_think_template
        )
    else:
        smol_recs: list[dict] = []
        smol_st = {"kept": 0, "dropped_dup": 0, "dropped_too_long": 0, "tokens": 0, "sub_counts": {}}
        carry = 0
        sub_streams = iter_smoltalk_streams(seed=seed, min_score=smoltalk_min_score)
        for i, (fname, w, gen) in enumerate(sub_streams):
            want = (smol_target - len(smol_recs)) if i == len(sub_streams) - 1 else (int(round(smol_target * w)) + carry)
            sub_recs, st = collect_from_stream(
                gen, max(0, want), seen_keys, tokenizer, max_length, f"smoltalk/{fname[:-8]}",
                use_think_template=use_think_template, log_every=3000,
            )
            smol_recs.extend(sub_recs)
            carry = max(0, want - len(sub_recs))
            smol_st["kept"] += st["kept"]
            smol_st["dropped_dup"] += st["dropped_dup"]
            smol_st["dropped_too_long"] += st["dropped_too_long"]
            smol_st["tokens"] += st["tokens"]
            smol_st["sub_counts"][fname[:-8]] = st["kept"]
        buckets["smoltalk"] = smol_recs
        filter_stats["smoltalk"] = smol_st

    # 3C. 人类校验地道中文（COIG-CQIA 11 简体子集）
    coig_stream = streams_override["coig_cqia"] if streams_override and "coig_cqia" in streams_override else iter_coig_stream(seed=seed)
    buckets["coig_cqia"], filter_stats["coig_cqia"] = collect_from_stream(
        coig_stream, quotas["coig_cqia"], seen_keys, tokenizer, max_length, "coig_cqia", use_think_template=use_think_template
    )

    # 3D. 精悍指令补充（Magpie-Qwen2-Pro-200K-Chinese）
    magpie_stream = streams_override["magpie_zh"] if streams_override and "magpie_zh" in streams_override else iter_magpie_stream(seed=seed)
    buckets["magpie_zh"], filter_stats["magpie_zh"] = collect_from_stream(
        magpie_stream, quotas["magpie_zh"], seen_keys, tokenizer, max_length, "magpie_zh", use_think_template=use_think_template
    )

    # 4. 分层零泄露切分 train / val 并全局打散
    train_records: list[dict] = []
    val_records: list[dict] = []
    source_split_counts: dict[str, dict] = {}
    for name, recs in buckets.items():
        tr, va = _split_bucket_zero_leak(recs, val_ratio=val_ratio, rng=rng)
        train_records.extend(tr)
        val_records.extend(va)
        source_split_counts[name] = {"train": len(tr), "val": len(va)}

    if not train_records:
        raise RuntimeError("清洗过滤后 SFT 训练集为空，请检查网络或过滤参数！")

    rng.shuffle(train_records)
    rng.shuffle(val_records)

    # 5. 原子落盘 JSONL + 元信息体检报告
    _atomic_write_jsonl(train_records, out_train)
    if out_val and val_records:
        _atomic_write_jsonl(val_records, out_val)

    train_tokens = sum(r["tokens"] for r in train_records)
    val_tokens = sum(r["tokens"] for r in val_records)
    think_n = sum(1 for r in train_records if has_thinking_turn(r["conversations"]))
    multi_n = sum(1 for r in train_records if is_multi_turn(r["conversations"]))

    meta = {
        "out_train": out_train,
        "out_val": out_val,
        "total_train": len(train_records),
        "total_val": len(val_records),
        "max_length": max_length,
        "use_think_template": use_think_template,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "avg_tokens_per_train": round(train_tokens / len(train_records), 1),
        "think_ratio": round(think_n / len(train_records), 4),
        "multi_turn_ratio": round(multi_n / len(train_records), 4),
        "source_counts": source_split_counts,
        "filter_stats": filter_stats,
        "elapsed_s": round(time.time() - t_all, 1),
    }

    meta_path = out_train + ".meta.json"
    tmp_meta = meta_path + ".tmp"
    with open(tmp_meta, "w", encoding="utf-8") as mf:
        json.dump(meta, mf, ensure_ascii=False, indent=2)
        mf.flush()
        os.fsync(mf.fileno())
    os.replace(tmp_meta, meta_path)

    print("=" * 72, flush=True)
    print(f"✅ Thymi-2 现代双模 SFT 精粮打包完成！总耗时 {meta['elapsed_s']:.1f}s", flush=True)
    print(f"   训练集: {out_train} ({meta['total_train']:,} 条, {train_tokens/1e6:.2f}M tok, 均长 {meta['avg_tokens_per_train']} tok)", flush=True)
    print(f"   验证集: {out_val} ({meta['total_val']:,} 条, {val_tokens/1e6:.2f}M tok)", flush=True)
    print(f"   慢思考占比: {meta['think_ratio']*100:.1f}% | 多轮对话占比: {meta['multi_turn_ratio']*100:.1f}%", flush=True)
    print(f"   各源分布: {source_split_counts}", flush=True)
    print("=" * 72, flush=True)
    return meta


def parse_args():
    parser = argparse.ArgumentParser(description="Thymi-2 现代中文双模思考 SFT 数据构建管线")
    parser.add_argument("--tokenizer", type=str, default="tokenizer/tokenizer.json")
    parser.add_argument("--out-train", type=str, default="data/processed/sft.jsonl")
    parser.add_argument("--out-val", type=str, default="data/processed/sft_val.jsonl")
    parser.add_argument("--target-samples", type=int, default=100_000, help="总目标对话条数（默认 10 万条）")
    parser.add_argument("--val-ratio", type=float, default=0.02, help="分层验证集比例（默认 2%%）")
    parser.add_argument("--max-length", type=int, default=2048, help="严格 token 上限（超长直接丢弃，绝不截断 </think>）")
    parser.add_argument("--identity-samples", type=int, default=800, help="内置 Thymi-2 自我认知与诚实样本条数")
    parser.add_argument("--r1-min-score", type=int, default=8, help="R1 慢思考最低质量分")
    parser.add_argument("--smoltalk-min-score", type=int, default=3, help="smoltalk-chinese 最低质量分")
    parser.add_argument("--extra-sft", type=str, default="", help="可选：本地自定义专业课/问答卡片 JSONL 路径")
    parser.add_argument("--no-think-template", action="store_true", help="关闭快答空 <think> 模板（需与 train_sft.py 一致）")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    tokenizer = None
    if args.tokenizer and os.path.exists(args.tokenizer):
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(args.tokenizer)
        print(f"📖 已加载分词器：{args.tokenizer} (vocab={tokenizer.get_vocab_size()})", flush=True)
    else:
        print(f"⚠️ 未找到分词器 {args.tokenizer}，退回字符启发式限长（正式打包请务必提供 32k tokenizer.json！）", flush=True)

    build_sft_dataset(
        tokenizer=tokenizer,
        out_train=args.out_train,
        out_val=args.out_val,
        target_samples=args.target_samples,
        val_ratio=args.val_ratio,
        max_length=args.max_length,
        identity_samples=args.identity_samples,
        r1_min_score=args.r1_min_score,
        smoltalk_min_score=args.smoltalk_min_score,
        extra_sft_path=args.extra_sft,
        use_think_template=(not args.no_think_template),
        seed=args.seed,
    )


if __name__ == "__main__":
    main()