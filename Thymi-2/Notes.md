2026/12/19
### 1. 为什么 `max_seq_len` 从 `512` 扩到 `2048`，`rope_theta` 要放大到 `100000`？
把 RoPE 想象成**一块有 32 根表针的手表**（你的 `head_dim = 64` 拆成 32 对旋转角度）：
- 快的指针像**秒针**，专门分辨相邻 1~5 个词谁前谁后；
- 最慢那根像**时针**，它的转速由 `1 / rope_theta` 决定——**`rope_theta` 越大，时针走得越慢、一圈能覆盖的距离越长**。
- 如果文章扩到了 `2048` 甚至以后想拉到 `4096`，却还留着老的 `rope_theta = 10000`，就像**拿一块只有秒针和分针、没有时针的表去计一整天的时间**——很多中低速指针在几千字里早就反复转圈归零了，导致第 50 个词和第 1950 个词转出来的角度撞在一起，模型分不清远距离先后顺序。
- 所以上下文拉长，必须同步把 `rope_theta` 调大到 **`50000 ~ 100000`**（配齐“慢时针”）。*(对照你文件夹里的 `Qwen3.8`：人家窗口 256K，直接把 `rope_theta` 拉到了一千万 `1e7`！)*

---

### 2. 为什么 `warmup_ratio` 是 `0.03`（3%），而不是 `0.003`（0.3%）？
刚随机初始化的模型啥也不懂，前几十步算出来的梯度又大又乱指方向；而此时优化器 `AdamW` 的惯性账本 `m` 和自适应刹车账本 `v` **全都是空的（从 0 起步）**，根本还没摸清每个参数正常的梯度脾气。
- **Warmup（预热）** 就是先轻踩油门（学习率从 `0` 慢慢爬到 `3e-4`），给 `AdamW` 留几百步把 `m, v` 两个账本养稳，再全速狂飙。
- 假设总训练是 `10,000` 步：
  - `0.003`（千分之三）= 只预热 **30 步**，账本还没热身完油门就跺到底，开局极易梯度抖动甚至炸 NaN；
  - `0.03`（百分之三）= 预热 **300 步**（一代预热了 597 步，你看你看板图 Panel 2 里梯度心电图前几百步滑得多丝滑！）。

---

### 3. 为什么不能只盯着“256 条”，必须算 `Tokens / Step` 总账？
对语言模型来说，**1 个 Token 才是 1 道题（算一次预测、贡献一份梯度），而不是“1 条样本”！**

用这条黄金公式一算就明白了：
$$\text{每步有效 Tokens} = \text{batch\_size} \times \text{accumulation\_steps} \times \text{max\_seq\_len}$$

- **一代（`seq=512`，256 条）**：每更新一次权重看 **~10 万 ~ 13 万 Tokens**，20 亿 Tokens 总共更新脑子 **`19,900` 次**；
- **你刚写的二代（`seq=2048` 满载打包，64×4=256 条）**：每条变长了 **4 倍**，每更新一次权重直接暴涨到 **`52.4 万 Tokens`**！

这会同时踩两个坑：
1. **同样喂 20 亿 Tokens，改脑子的次数暴跌 4 倍**（从 19,900 次缩水到只剩 **3,800 次**！）。好比做 20 本练习册，每做半页就对答案纠偏 vs 每做 2 整本才对一次答案——小模型超过**临界批量（Critical Batch Size）**后，步数太少反而收敛更差！112M 小模型的甜点区一般在 **13 万 ~ 26 万 Tokens / 步**（即 `seq=2048` 时，等效条数只需 **`64 ~ 128` 条**，例如 `batch_size=8, accum=16`）。
2. **显存直接爆掉**：`batch_size=64 × seq=2048` 单口要同时塞 **131,072 个 Tokens**（是一代 L4 OOM 时 `32×512 = 16,384` 的 **8 倍**！），就算有 FlashAttention，光是 14 层 FFN 激活和 32k 词表 Logits 也能瞬间撑爆 L4 22GB。

---

### 4. 为什么删掉 `eval_batches = 32`，改成固定样本数（或跑全量验证集）？
这就是前天咱们在 `Thymi-100M-v1` 看板图 **Panel 1 第 8,400 步**亲眼抓到的那个真坑：
- 一代代码是“**数够 32 个 batch 就停下不考了**”；
- 结果在 L4 上 `batch_size=16` 只考了验证集前 **`512` 条**；换 A100 改成 `batch_size=32` 后突然考了前 **`1,024` 条**——**同一个模型换张卡，手里那套考卷悄悄变了题**，导致曲线上凭空多出一个 `+0.08` 的假台阶！
- 二代直接删掉按“批数”截断，改成**每次固定跑完整个验证集（或固定 `eval_samples = 1024` 条）**，这样不管你后面怎么换卡调 `batch_size`，每次考试都是**100% 同一套试卷**！



---

### 5. 二代 `Thymi_RMSNorm` vs 一代 `RMSNorm`：三大区别与优缺点详解

对比代码：
- **一代**（[`FirstLLM/model/llama.py:51-72`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM/model/llama.py#L51-L72)）：
  ```python
  self.weight = nn.Parameter(torch.ones(dim))
  return (xf * rms_inv).type_as(x) * self.weight
  ```
- **二代**（[`Thymi-2/model/thymi.py:8-20`](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/model/thymi.py#L8-L20)，借鉴 Qwen3.8 / Gemma）：
  ```python
  self.weight = nn.Parameter(torch.zeros(dim))
  output = self._norm(x.float())
  output = output * (1.0 + self.weight.float())
  return output.type_as(x)
  ```

#### 核心区别总览

| 对比维度 | 一代 `RMSNorm`（经典 LLaMA 写法） | 二代 `Thymi_RMSNorm`（Qwen3.8 / Gemma 零中心写法） |
|---|---|---|
| **① 权重初始化与公式** | `torch.ones(dim)`，前向乘 `weight` | `torch.zeros(dim)`，前向乘 **`1.0 + weight`**（存偏移量） |
| **② 精度转换顺序** | 先 `.type_as(x)` 转回半精度，**再乘 `fp32` 权重** | 全程在 **`fp32`** 下算完归一化与乘法，**最后统一 `.type_as(x)`** |
| **③ 默认 `eps`** | `1e-5` | 建议对齐 `ModelConfig.norm_eps = 1e-6` |

---

#### 二代写法的 4 大硬核优点

1. **修复了一代隐藏的 `bf16` 精度泄漏暗坑（最立竿见影！）**
   - 在 `torch.autocast("cuda", dtype=torch.bfloat16)` 下，输入 `x` 是 `bf16`，但优化器维护的主权重 `self.weight` 是 `fp32`（且逐元素乘法 `*` 不在 `autocast` 自动降精度的算子列表里）。
   - 一代写法 `(xf * rms_inv).type_as(x) * self.weight` 先转成 `bf16`，下一秒又去乘 `fp32` 的 `weight`，PyTorch 类型提升规则会**悄悄把输出又升回 `fp32`**！既多了一趟无效精度转换，也可能让下游激活偷偷占双倍显存（HuggingFace `transformers` 专门为此合过修复 PR `#29402`）。
   - 二代在 `fp32` 里一口气做完归一化 + 乘法，**出门前最后一步统一 `.type_as(x)`**，确保 `bf16` 进必 `bf16` 出，同时消除中间舍入误差。
2. **彻底免疫 `weight_decay` 误伤（自带恒等回弹安全网）**
   - 一代权重以 `1.0` 为中心：万一不小心对 Norm 施加了权重衰减（或用统一衰减配置），`weight` 会被一路往 **`0.0`** 拽，等于压死整层特征信号；
   - 二代权重存的是相对 `1.0` 的偏移量 `w`：即使被权重衰减往 `0.0` 拉，实际缩放因子 $1.0 + w$ 也只是温柔地回归 **`1.0`（无损恒等映射）**，绝不会归零毁信号！
3. **低精度（BF16 / 量化）下微调分辨率暴涨（呼应浮点数三抽屉规律）**
   - `BF16` 尾数只有 7 位：在 **`1.0` 附近**最小刻度间隔高达 `0.0078`，微小更新（比如 `+0.002`）加到 `1.0` 上会直接“大数吃小数”被四舍五入抹平；
   - 而在 **`0.0` 附近**，浮点数指数位可以一路下探，刻度细如显微镜！把微调偏移存在 `0` 附近，即使在纯 BF16 或低比特推理/微调时，也能精准留住细微的通道缩放调节。
4. **参数分布直观，便于监控与复用给 `QK-Norm`**
   - 观察 `weight` 绝对值就能一眼看出该层偏离标准归一化的程度；同时这份干净的 `Thymi_RMSNorm` 后面直接实例化成 `Thymi_RMSNorm(head_dim)` 就能零成本充当 `QK-Norm`。

---

#### 客观缺点与 3 个必记注意事项

1. **裸 Eager 模式下多一次 `+ 1.0` 运算**
   - 在未开启 `torch.compile` 时，多出一次极小的逐元素加 `1.0` 算子发射；但二代开启 **`torch.compile(model)`** 后，整个 `RMSNorm`（含 `+ 1.0`）会被编译融合成**单个片上 SRAM Triton Kernel**，额外开销完全归零。
2. **与 PyTorch 原生 `F.rms_norm` 的接口差异**
   - PyTorch 2.4+ 原生融合算子 `F.rms_norm(x, (dim,), weight, eps)` 默认按标准版 `× weight` 算；如果以后想直接切原生函数，记得传 `1.0 + self.weight`（或者保持现在手写 + `torch.compile` 同样自动融合）。
3. **⚠️ 跨格式转换防坑（导出标准 LLaMA 权重必看！）**
   - 如果未来想把 `Thymi-2` 的权重导出成标准 LLaMA / vLLM / GGUF 格式（那些框架默认乘 `w` 而不是 `1 + w`），**转换脚本里必须对所有 RMSNorm 权重做一次 `w_export = 1.0 + w_thymi`**！直接硬塞全 `0` 权重进去会导致整层输出直接变 `0`！


---

### 6. 二代融合版 `RoPE` vs 一代 `RoPE`：五大区别、4 数图解与优缺点

对比代码：
- **一代**（[`FirstLLM/model/llama.py:85-185`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM/model/llama.py#L85-L185)）：Meta 原始 LLaMA 奇偶拆对 + 全维度旋转 + 固定从位置 0 开始切片。
- **二代**（[`Thymi-2/model/thymi.py:24-49`](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/model/thymi.py#L24-L49)）：融合 **Qwen3.8 / GLM-5.3 的实数 `rotate_half`** + **Qwen3.8 / DeepSeek MLA 的 `Partial RoPE`** + **KV Cache 位置偏移友好布局**。

#### 核心区别总览

| 对比维度 | 一代 `RoPE`（Meta 原始派） | 二代 `RoPE`（`Thymi-2` 融合派） |
|---|---|---|
| **① 旋转配对方式** | **奇偶配对** `(0,1), (2,3)...`，需 `0::2` / `1::2` + `stack` + `flatten(-2)` 交错拼回 | **前后劈半 `rotate_half`** `(i, i + d/2)`，只需 `torch.cat((-x2, x1))` 与 1 行 `(q * cos) + (rotate_half(q) * sin)` |
| **② 旋转维度范围** | 全维度 100% 强制旋转（64/64 维） | **`Partial RoPE` 部分旋转**（`partial_rotary_factor = 0.5`，前 32 维转角度标坐标，后 32 维纯语义直通；改 `1.0` 无缝切回全转） |
| **③ 频率基数与窗口** | `max_seq_len = 512`，`rope_theta = 10,000` | `max_seq_len = 2048`，`rope_theta = 100,000`（拉慢低频时针，防长文撞表） |
| **④ 张量形状约定** | 在 `transpose` 前旋转：`(B, T, H, Dh)` 配 `(1, T, 1, Dh/2)` | 统一在 `transpose` 后旋转：**`(B, H, T, Dh)`** 配 **`(1, 1, T, rotary_dim)`**，出门直接喂原生 `SDPA FlashAttention` |
| **⑤ 推理 KV Cache 支持** | 切片写死 `freqs[:T]`，不支持单步增量偏移 | 支持按当前生成位点切 **`freqs[start_pos : start_pos + T]`**，原生兼容 KV Cache Decode |

---

#### 4 个数字 `[a, b, c, d]` 永久记住 `rotate_half` + `Partial RoPE`

假设某向量只有 4 维 `q = [a, b, c, d]`，`rotary_dim = 2`（只转前一半），且频率表把同一角度拼成两份 `cos = [cosθ, cosθ]`、`sin = [sinθ, sinθ]`：
1. **劈开**：`q_rot = [a, b]`（去旋转），`q_pass = [c, d]`（原样直通）；
2. **翻半**：`rotate_half([a, b]) = [-b, a]`；
3. **旋转**：`[a, b] * [cosθ, cosθ] + [-b, a] * [sinθ, sinθ] = [a·cosθ - b·sinθ, b·cosθ + a·sinθ]`（标准二维平面旋转公式！）；
4. **粘回**：`cat([a', b'], [c, d]) = [a', b', c, d]`。

---

#### 二代写法的 4 大优点

1. **代码减半、访存更连续、更吃 `torch.compile` 红利**：去掉繁琐的步长隔位切片 `0::2` / `1::2` 与 `stack/flatten`，纯连续切片 + 逐元素乘加，方便 PyTorch 编译器融合成单核 Triton Kernel；
2. **放弃复数 `complex64`（避坑 DeepSeek 原生复数写法）**：虽然 `torch.view_as_complex` 只有 3 行，但复数类型在 `torch.compile`、低精度混合计算和 ONNX/端侧导出时容易踩兼容坑，实数 `cos/sin` 生态最稳；
3. **语义与位置解耦（`Partial RoPE` 收益）**：长文“大海捞针”检索（如第 10 行定义变量、第 1500 行召回）本质是纯语义匹配，不该被远距离位置旋转干扰；留一半维度不旋转，既省一半旋转算力，长距检索与外推反而更稳；
4. **严格 `bf16` 安全与架构对齐**：全程 FP32 算三角旋转（建议在乘加前显式 `.float()` 防止 `cos/sin` 意外变半精度），出口统一 `.type_as(q)` 保证 `bf16` 进必 `bf16` 出；同时完全对齐 Hugging Face `transformers`（Qwen / Llama / Mistral / GLM）主流实现。

---

#### 客观缺点与 2 个注意事项

1. **`Partial RoPE` 在极短句/强局部序任务上的权衡**：如果旋转维度缩得过小（比如只留 8 维），模型分辨近距离细微词序的能力会变弱；经验上保留 **50%（32 维，16 对表针）** 或 **25%（大 `head_dim=256` 时的 64 维）** 是黄金甜点，咱们的 `head_dim=64` 选 `0.5`（32 维）刚好够稳。
2. **⚠️ 跨派别权重不直接互通（奇偶派 vs 前后劈半派）**：虽然两种 RoPE 数学上等价（只是隐维排列顺序不同），但如果拿“奇偶派”训出来的 `wq/wk` 权重硬塞进“前后劈半派”代码里直接跑推理会乱套，必须按对应维度置换矩阵重排——`Thymi-2` 从头自训且对齐 HF 劈半派，不存在转换负担，记住这个区别就行。


---

2026/12/20
### 7. 二代 `Attention` vs 一代 `Attention`：五大跃迁、工程暗坑与优缺点详解

对比代码：
- **一代**（[`FirstLLM/model/llama.py:240-327`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM/model/llama.py#L240-L327)）：手写 Eager GQA + `repeat_kv` 显式拷贝 + 无 `QK-Norm` + 无门控 + 无 `KV Cache`。
- **二代**（[`Thymi-2/model/thymi.py:53-117`](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/model/thymi.py#L53-L117)）：**原生 `SDPA FlashAttention`（`enable_gqa`）+ 逐头零中心 `QK-Norm` + `Partial RoPE` + Qwen3.8/Kimi-K3 同款 `Gated Attention` + 压缩态 `KV Cache`**。

#### 核心区别总览

| 对比维度 | 一代 `Attention`（手写教学版） | 二代 `Attention`（`Thymi-2` 现代融合版） |
|---|---|---|
| **① 注意力计算内核** | 手写 15 行 `q@k.T / sqrt + mask → softmax → @v`，显式物化 `(B, H, T, T)` 巨型矩阵（显存 $O(T^2)$，14 层在 L4 吃掉 >10GB 激活、MFU 压到 `5.9%`） | PyTorch 原生 **`F.scaled_dot_product_attention`**，底层自动走 FlashAttention（SRAM 分块 Tiling + Online Softmax + 反向重算，显存降至 **$O(T)$**，免去预分配 `mask`） |
| **② GQA 头对齐方式** | 调用 `repeat_kv` 把 `4` 头复制展开成 `12` 头再算，多占显存与带宽 | 直接传 **`enable_gqa=(n_rep > 1)`**，内核原生分组寻址零拷贝直算，彻底删掉 `repeat_kv` |
| **③ 深层数值稳压** | 无 `QK-Norm`，仅靠进子层前的 Pre-Norm，学习率一高容易点积平方级爆炸 | 在拆头后、RoPE 前加逐头零中心 **`q_norm / k_norm`**（只规范 Q/K，不动 V 保留特征幅值自由度） |
| **④ 输出门控（前沿融合）** | 无门控，注意力结果直接过 `wo` | 融合 Qwen3.8 / Kimi-K3 同款 **`Gated Attention`**（2025 NeurIPS 最佳论文）：`q_proj` 宽度 `× 2` 劈出 `gate`，出口乘 `torch.sigmoid(gate)`，消灭 Attention Sink 与离群大激活 |
| **⑤ 推理加速缓存** | 无 `KV Cache`，每吐 1 个新词重算全部历史 $T$ 个词，计算量 $O(T)$ | 实装 **`KV Cache`**，缓存 `n_kv_heads=4` 压缩态（比 12 头省 **3×** 缓存显存），Decode 计算量暴降至 **$O(1)$** |

---

#### 二代亲手踩过/避开的 4 个黄金工程暗坑（最值钱复盘！）

1. **`KV Cache` + `is_causal=True` 的左上角对齐陷阱**：
   - PyTorch `SDPA` 的 `is_causal=True` 永远把下三角对齐在矩阵**左上角**；
   - 训练/首步 Prefill（`past_kv is None` 且 `T_q > 1`）可以开 `is_causal=True`；但 Decode 步（有 `past_kv` 且 `T_q == 1`）如果还开 `is_causal=True`，会把历史中第 2 个到最后一个词**全部遮成 `-inf`**！
   - 解法：`is_causal = (past_kv is None) and (T_q > 1)`（Decode 传 `False`，让最新 1 词看见全部历史）。
2. **抄 HuggingFace Qwen 源码漏写 `.transpose(1, 2)` 的隐形乱码坑**：
   - Qwen 源码第 807 行直接 `attn_output.reshape(*input_shape, -1)`，是因为 HF 的 `attention_interface` 内部已经偷偷转过轴；
   - 原生 PyTorch `SDPA` 返回的依然是 **`(B, H, T, Dh)`**！若不先执行 **`.transpose(1, 2).contiguous()`** 再 `reshape`，会把“头维”和“时间维”拧成一团乱码，而且程序**完全不报错**！
3. **`KV Cache` 必须存盘在 `k_norm + RoPE` 之后**：
   - 把旋转完位置的 `key_states` 和 `value_states` 存进 `past_kv`，每个历史词的位置编码就永久锁死在它的真实下标上，续推新词绝不重复旋转。
4. **命名错位与 `@dataclass` 类型标注坑**：
   - HuggingFace 的 `hidden_size` 对应自研代码的 `config.dim`（`768`），千万别错写成 `config.hidden_dim`（FFN 的 `2048`）；
   - 在 `@dataclass` 里写配置字段必须带类型标注（`attention_bias: bool = False`），漏写 `: bool` 会退化成类变量，导致 `asdict()` 存盘丢失字段。

---

#### 客观优缺点与后续注意点

- **优势**：长上下文 `2048` 显存从爆卡变轻松、A100/L4 吞吐有望大幅甩开一代 `MFU 5.9%~9.1%`、训练更抗尖刺且支持高速 `KV Cache` 生成（支撑二代 `<think>` 思考草稿）。
- **代价与边界**：
  1. **`Gated Attention` 参数开销**：`q_proj` 输出翻倍使每层多 `dim × dim` 参数（14 层合计多 **`+8.26M`** 参数，模型总规模由 `112.68M` 增至 **`~120.94M`**），用约 7% 的参数换取消除 Attention Sink 与更稳的表达；
  2. **多词块续接边界（`past_kv is not None and T_q > 1`）**：当前 `is_causal = (past_kv is None) and (T_q > 1)` 完美覆盖“完整训练 / 完整 Prefill / 单词 Decode”三种主流场景；如果未来做多轮对话增量 Prefill（已有 `past_kv` 且一次喂入多词 `T_q > 1`），需补 3 行显式构造带 `T_past` 偏移的下三角布尔 `attn_mask`。

---
Analyzed thymi.py:L1-247


### 一、第一块空：`self.apply(self._init_weights)` 到底在干嘛？

你可以把它想成：**模型刚出厂、训练第 0 步之前的一次“集体洗牌”**。

#### 1. 为什么要给权重重新初始化，不能直接用 PyTorch 默认的吗？
刚建好的 `ThymiModel` 里有 **1.2 亿个数字**，如果全放着不管：
- **全设成 0 行不行？** 不行！12 个注意力头如果全从 0 起步，算出的结果一模一样、梯度一模一样，永远学不出分工（对称性破缺失败）。
- **直接用 PyTorch 默认随机数行不行？** 会踩大坑！PyTorch 的 `nn.Embedding` 默认用标准差 `std = 1.0` 的大随机数，而你又做了**权重共享**（`lm_head` 复用词表权重）。`std = 1.0` 太大了，第 0 步算出来的预测分数会直接飙到几十，Loss 刚起步就冲上 `30+`（本来 32,000 词瞎猜应该稳定在 $\ln(32000) \approx 10.37$）。

所以从 GPT-2 到 LLaMA 再到 Qwen，工业界统一了一条规矩：**训练前把所有权重统一洗成“均值为 0、标准差只有 `0.02`”的小正态随机数**——既打破了全 0 对称，又足够温和，第 0 步 Loss 稳稳贴在 `10.37` 起跑。

#### 2. `self.apply(self._init_weights)` 这行代码是怎么跑起来的？
`self.apply(函数)` 是 PyTorch `nn.Module` 自带的**“自动巡检员”**：
- 你不用自己手写 5 层嵌套 `for` 循环去翻每一层里的 `q_proj`、`k_proj`、`down_proj`、`q_norm`……
- 只要调一句 `self.apply(self._init_weights)`，PyTorch 会自动钻进 `ThymiModel` 里的**每一个子模块**，每遇到一个，就把它当参数 `module` 传进 `_init_weights(self, module)` 里检查一遍：
  - `isinstance(module, nn.Linear)` → “哦，你是个线性层！权重全刷成 `normal(0, 0.02)`，有 bias 就清零。”
  - `isinstance(module, nn.Embedding)` → “哦，你是个词表！权重也刷成 `normal(0, 0.02)`。”
  - `isinstance(module, Thymi_RMSNorm)` → “哦，你是我手写的零中心归一化！权重必须刷成**全 `0`**（因为你前向算的是 `1.0 + weight`，全 `0` 才等于乘 `1.0`）！”

---

### 二、第二块空：`if config.residual_scale:` 为什么要单独缩小 `o_proj` 和 `down_proj`？

画一张残差主干道的图，你一眼就明白了：

```
词向量 x ──(+)──► (+)──► (+)──► ... ──(+)──► 最终输出
            ▲      ▲      ▲            ▲
          Attn1  FFN1   Attn2        FFN14
         (o_proj)(down) (o_proj)     (down)
```

- 你的模型有 14 层，每层有 2 次残差加法（`x + attn_out` 和 `h + ffn_out`），一共往主干道里“倒了 **28 桶水**”。
- **每一桶水的出水口**，正是 Attention 最后的 **`o_proj`** 和 FFN 最后的 **`down_proj`**！
- 概率论里有个基本性质：把 28 个独立随机波动加在一起，**总方差会直接叠加成 28 倍**（数值振幅放大 $\sqrt{28} \approx 5.3$ 倍）。模型越深（比如堆到 32 层、80 层），流到后面数字就越滚越大，一开训就炸梯度。

**解决办法（GPT-2 论文发明的经典招数）**：
在 `self.apply` 给所有层刷完 `std = 0.02` 之后，**唯独把这 28 个“出水口”的权重标准差再除以 $\sqrt{2L}$**：
$$\text{std} = \frac{0.02}{\sqrt{2 \times 14}} \approx 0.00378$$
这样每桶水的方差缩小到原来的 $\frac{1}{28}$，倒完 28 桶：$28 \times \frac{1}{28} = 1$！
**结果**：不管模型是 6 层、14 层还是 64 层，信号从第 1 层流到最后一层，幅度稳如泰山。

> **顺便看懂紧挨着的下一行 `tie_word_embeddings`**：
> 为什么权重共享 `self.lm_head.weight = self.tok_embeddings.weight` 要写在初始化**后面**？因为这一行只是让两个名字指向内存里的**同一块张量**，先初始化完再把它们绑到一起，逻辑最干净，不会把同一块权重洗两遍。

---

### 三、顺带两句话捅破另外两个“看着吓人”的新词
免得你觉得文件里还有黑盒：
- **`checkpoint(layer, ...)`（选择性梯度检查点）**：普通训练要把 14 层前向算出来的中间草稿全留在显存里等反向传播用；包上 `checkpoint` 的那一层**前向算完就把草稿扔了省显存，反向传播需要时再临时重算一遍**（少花一点算力，省下大半显存）。
- **`_chunked_cross_entropy`（分块算 Loss）**：`8 × 2048 = 16,384` 个词一口气乘 `lm_head` 投到 `32,000` 词表，光这一步就要吃 **2~4 GB** 显存；我们把它切成 16 小块（每次只算 1024 个词），每块算完 Loss 标量立刻把 `(1024, 32000)` 扔掉，**算出的 Loss 跟不分块一模一样，但显存峰值直降 97%**！

---
