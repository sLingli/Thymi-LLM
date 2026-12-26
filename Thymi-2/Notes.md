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

### 8. 二代总装：`Thymi_MLP` / `DecoderLayer` / `ThymiModel` / `generate()` 全景复盘（vs 一代）

对比代码：
- **一代**（[`FirstLLM/model/llama.py:334-578`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM/model/llama.py#L334-L578)）：三矩阵拆开 SwiGLU + 默认 PyTorch 初始化 + 全量 FP32 Logits 交叉熵 + 无缓存 $O(T^2)$ `generate()`。
- **二代**（[`Thymi-2/model/thymi.py:122-324`](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/model/thymi.py#L122-L324)）：融合 `gate_up_proj` SwiGLU + `0.02` 规范初始化与残差缩放 + `checkpoint_stride` 选择性重算 + 分块真·省显存交叉熵 + 带 `KV Cache` / `Top-p` / `<think>` 思考预算刹车的现代推理引擎。

#### 核心区别总览

| 对比维度 | 一代 `MiniLLaMA`（100.39M） | 二代 `ThymiModel`（**120.94M**，精确 `120,937,984`） |
|---|---|---|
| **① FFN（SwiGLU）** | `w1 / w3 / w2` 三个独立矩阵 | `gate_proj` + `up_proj` 融合为 **`gate_up_proj (D → 2H)`** + `.chunk(2)`，参数零增加但少一次矩阵乘启动、更吃满 Tensor Core |
| **② DecoderLayer** | 需透传上三角 `mask`，`Attention` 返回单张量 | 删除 `mask` buffer；先拆包 **`attn_out, new_kv = self.attention(...)`** 再残差相加，把 `new_kv` 传给整机 |
| **③ 权重初始化** | 未手写，直接用 PyTorch 默认（`Embedding std=1.0` 偏大） | **`_init_weights`** 统一 `normal(0, 0.02)` + 零中心 Norm 归零 + **`residual_scale`** 单独把 `o_proj / down_proj` 缩至 $\frac{0.02}{\sqrt{2L}}$ |
| **④ 出口交叉熵显存** | 全量 `lm_head(h)` 物化巨型 FP32 Logits（一代 L4 撞 `1000 MiB` OOM） | **`_chunked_cross_entropy`** 每 1024 token 分块 + `checkpoint` 释放临时 logits，出口显存峰值降 **97%**（~4.2 GB → ~128 MB），数学完全等价 |
| **⑤ 显存重算机制** | 无（全量保存 14 层中间激活） | **`checkpoint_stride`** 选择性梯度检查点（`0` 关 / `1` 全重算 / `2` 隔层重算） |
| **⑥ 推理 `generate()`** | 每步重算全文 $O(T)$；只有 `temp / top_k / rep_penalty`；无停机与思考控制 | **Prefill + Decode 两阶段 `KV Cache`**（$O(1)$）+ **`Top-p` 核采样** + `temp<=0` 贪心 + **`eos_token_id` 提前停机** + **`max_think_tokens` 硬刹车注入 `</think>`** |

> **开源 FFN 三流派调研备忘**：Qwen3.8 用纯正 SwiGLU；GLM-5.3 与 DeepSeek-V4.1 为防 FP8/FP4 量化溢出加了 `clamp(limit)` 硬限幅；Kimi-K3 创新了光滑可导软封顶 `SiTU-GLU`（$\beta \tanh(g/\beta)\sigma(g)\cdot u$）。`Thymi-2` 跑 BF16 120M 选用最稳、零额外超参的**融合 `gate_up_proj` SwiGLU**。

---

#### 8.1 第一块硬核原理：`self.apply(self._init_weights)` 到底在干嘛？

可以把它想成：**模型刚出厂、训练第 0 步之前的一次“集体洗牌”**。

1. **为什么不能全 0，也不能裸用 PyTorch 默认随机？**
   - **全设 0**：12 个头算出的结果与梯度永远一模一样，彻底学不出分工（对称性破缺失败）。
   - **PyTorch 默认**：`nn.Embedding` 默认 `std = 1.0` 太大，配合权重共享（`lm_head` 复用词表），第 0 步 logits 会直接飙到几十，Loss 开局炸上 `30+`（正常 32,000 词瞎猜应贴在 $\ln(32000) \approx 10.37$）。
   - 工业界统一标准：**统一洗成均值 `0`、标准差 `0.02` 的小正态随机数**（单测 `V=512` 实测第 0 步初始 Loss = **`6.2588`**，精准贴合理论基准 $\ln(512) = \mathbf{6.2383}$！）。
2. **`self.apply(self._init_weights)` 怎么工作？**
   - `self.apply(fn)` 是 PyTorch 自带的**递归巡检员**，自动钻进每一层把每个子模块传进 `_init_weights(module)`：
     - `nn.Linear` / `nn.Embedding` → `normal_(weight, 0, 0.02)`（有 bias 则 `zeros_`）；
     - `Thymi_RMSNorm` → 零中心必须 **`zeros_(weight)`**（保证 `1.0 + weight == 1.0`）。

---

#### 8.2 第二块硬核原理：`residual_scale` 为什么要单独缩小 `o_proj` 和 `down_proj`？

```
词向量 x ──(+)──► (+)──► (+)──► ... ──(+)──► 最终输出
            ▲      ▲      ▲            ▲
          Attn1  FFN1   Attn2        FFN14
         (o_proj)(down) (o_proj)     (down)
```

- 14 层 × 每层 2 次残差相加 = 往主干河道里倒了 **28 桶水**，出水口正是每层的 **`o_proj`** 和 **`down_proj`**。
- 28 个独立随机波动累加，总方差会叠加成 **28 倍**（振幅放大 $\sqrt{28} \approx 5.3$ 倍），层数越深越容易一开训就炸梯度。
- **GPT-2 经典解法**：在 `self.apply` 之后，单独把这 28 个出水口的标准差覆写为：
  $$\text{std} = \frac{0.02}{\sqrt{2 \times L}} = \frac{0.02}{\sqrt{28}} \approx 0.00378$$
  每桶水方差缩为 $\frac{1}{28}$，倒完 28 桶：$28 \times \frac{1}{28} = 1$，从第 1 层到第 14 层信号幅度稳如泰山。
- **初始化顺序铁律**：先 `self.apply(_init_weights)` → 再 `residual_scale` 覆写 `o_proj / down_proj` → 最后 `tie_word_embeddings`（让 `lm_head.weight` 指向 `tok_embeddings.weight` 同一块内存，避免把共享权重刷两遍）。
- *(Mypy 工程小贴士：遍历 `nn.ModuleList` 时 Mypy 只认出基类 `nn.Module`，加一句 `assert isinstance(layer, DecoderLayer)` 既消红线又多一层断言。)*

---

#### 8.3 显存压榨双剑客：`checkpoint_stride` 与 `_chunked_cross_entropy`

- **`checkpoint(layer, ..., use_reentrant=False)`（选择性梯度检查点）**：前向算完就把该层中间激活扔掉省显存，反向传播用到它时再临时重算一遍；`checkpoint_stride=2` 可隔层重算，用少量算力换大半显存。
- **`_chunked_cross_entropy`（真·省显存分块交叉熵）**：
  - `8 × 2048 = 16,384` 个词一口气乘 `lm_head` 投到 `32,000` 词表，光 logits + 梯度峰值高达 **~4.2 GB**；
  - 切成每次 1024 个词逐块进 `lm_head` + `F.cross_entropy`，**并且训练时每块必须包 `checkpoint`**（否则 autograd 会把 16 块的 `logits_chunk` 全攒在显存里直到 backward，等于白切！）；
  - 包上 `checkpoint` 后，显存里永远只活 1 块 `(1024, 32000)` ≈ **128 MB**，数学结果与全量 CE 精确一致（单测 `chunk=7` 除不尽尾巴场景误差 `< 1e-5`）。

---

#### 8.4 `generate()` 现代推理引擎：流水线顺序与踩坑收获

1. **为什么流水线顺序不能乱？**
   - **`Prefill / Decode` 分流 + `.float()`**：第 0 步喂全文，第 1 步起只喂上一步刚吐出的 `idx_next`（先查 `past_kvs[0][0].size(2) >= max_seq_len` 防 RoPE 越界）；出口只对最后一个位置转 `.float()`，几乎零显存开销却让 `Top-p` 累加概率免受 BF16 舍入误差。
   - **`repetition_penalty` 在最前**：放在 `temperature <= 0` 分支外面，确保连贪心解码也能抑制复读。
   - **`temperature` → `top_k` → `top_p` → `softmax`**：`top_p` 依赖 `softmax` 概率累加，必须先除温度、再过 `top_k` 把尾巴置 `-inf`、再由 `top_p` 动态收口（记得 `remove_mask` 右移 1 格 + 首位置 `False`，永远保底留住第 1 名）。
   - **`max_think_tokens` 硬刹车夹在“采样之后、`cat` 之前”**：到预算最后一步仍未闭合时，把 `idx_next` 强行替换成 `think_end_id`，这样历史序列 `idx` 与下一拍 Decode 喂入的 `inp = idx_next` 同时收到 `</think>`，模型下一拍立刻转入正文作答。
   - **`eos_token_id` 放在 `cat` 之后**：保留完整结束符后立刻 `break` 提前收工。
2. **单测偶遇的绝妙物理现象（`[39, 39, 39, 500, 500, 500, 500, 500]`）**：
   - 未训练的新模型因为开了**残差缩放**，出口向量很接近输入词向量 $E[t]$；又因为**权重共享**，`lm_head` 乘 $E^\top$ 时自身点积 $E[t]\cdot E[t]$ 天然最大，所以没训过的模型会复读当前 token！
   - 当思考刹车在第 4 步强行塞进 `500` 后，第 5 步立刻从复读 `39` 切成了复读 `500`——一次单测顺带肉眼证实了**残差缩放、权重共享、思考刹车与 KV Cache 透传**四项机制全部真实生效！

---

#### 8.5 里程碑存档（2026/12/20）
- **`Thymi-2` 模型本体（[`model/thymi.py`](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/model/thymi.py)）正式竣工**：精确参数量 **`120,937,984`（120.94M）**，与 [`config/thymi_config.py`](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/config/thymi_config.py) 理论核算**一字不差**；`RMSNorm` / `RoPE` / `Attention` / `MLP+DecoderLayer` / `ThymiModel+generate` 全部完成模块化构建。
- **下一大关预告**：分词器升级（`32,000` 词表 + `<think>`/`</think>` Special Token）& `uint16 memmap` + Sample Packing（`pad = 0%`）高速粮草管线。


---

2026/12/21
### 9. 二代现代 BPE 分词器 vs 一代分词器：六大升级与 Special Tokens 命名玄机

对比代码：
- **一代**（[`FirstLLM_100M_Colab/data/train_tokenizer.py`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/data/train_tokenizer.py)）：16k 词表 + 5 个特殊符 + `NFKC()` 强归一化 + 老 GPT-2 默认 `ByteLevel` 正则 + 字节数误传进度条。
- **二代**（[`Thymi-2/tokenizer/train_tokenizer.py`](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/tokenizer/train_tokenizer.py)）：32k 词表 + 8 个规范特殊符（含 `<think>`/`</think>`）+ 零归一化无损往返 + Qwen / LLaMA-3 风格单数字拆分正则 + `max_samples` 抽样与 `argparse` 命令行化。

#### 9.1 六处改动分别好在哪里、有什么用？

| 对比维度 | 一代分词器 | 二代分词器（`Thymi-2`） | 核心收益与用处 |
|---|---|---|---|
| **① 词表大小** | `16,000` | **`32,000`** | 中文常用词与英文词根翻倍，**压缩率提升 ~15%~25%**（同样 2048 窗口装更多内容、生成吐字更快）；`% 64 == 0` 吃满 Tensor Core，且 `<= 65535` 完美装进 **`uint16`**（1 token 仅 2 字节）。代价是嵌入层多 `12.3M` 参数（因权重共享，`lm_head` 零额外参数，性价比极高） |
| **② Special Tokens** | 仅 5 个（无独立 `<pad>`，拿 `<unk>` ID `0` 混充；用 `<s>`/`</s>`） | 规范 **8 个（ID `0~7` 锁死）**：`<pad>`, `<unk>`, `<\|bos\|>`, `<\|eos\|>`, `<\|im_start\|>`, `<\|im_end\|>`, `<think>`, `</think>` | `<pad>` 与 `<unk>` 彻底分家；`<\|eos\|>` 给下一步 **Sample Packing** 当文章分隔墙防串戏；`<think>`/`</think>` 锁死为**不可拆分的单 Token**，支撑思考模式与 `generate()` 硬刹车 |
| **③ 文本归一化** | 开了 **`NFKC()`** | **彻底删除 `NFKC()`**（零归一化） | `NFKC` 会静默篡改原文（把数学上标 `x²` 暴力改成 `x2`、把 `½` 改成 `1/2`、改变特殊符号）；删掉后与 GPT-4 / LLaMA-3 / DeepSeek 一致，实现中文/代码缩进/数学公式/Emoji **100% 字节无损往返** |
| **④ 预切分正则** | 默认 `ByteLevel()`（内置老 GPT-2 正则，`\p{N}+` 绑整串数字） | **`Split(Regex(PAT))` + `ByteLevel(use_regex=False)`**（核心 **`\p{N}` 单数字拆分**） | 老正则会把 `2026`、`1234` 粘成单 token，小模型看不见个十百千位导致算术极差；强制把每个数字单独拆开（`['2','0','2','6']`）大幅提升数学和计数推理，同时保护代码缩进与中英文/标点边界不乱粘 |
| **⑤ 进度条与抽样** | `length=os.path.getsize()`（把字节数当条数传，进度条不准；必须扫完整个几十 GB 文件） | **`read_texts(..., max_samples=...)`** + `length=max_samples` | 训 32k 词表抽 `50万~100万` 条高多样性语料即可几分钟出炉，不用苦等全量扫描，进度条也 100% 精准 |
| **⑥ 工程化与自检** | 写死路径，只测一句短中文，默认 `skip_special_tokens=True` | **`argparse` 命令行参数** + 综合无损自检（`skip_special_tokens=False` 严格 `==` 断言） | 本地秒测 / Colab 实训无缝切换；存盘瞬间自动核对 8 个 ID、单数字切分与 `<think>` 原样还原 |

---

#### 9.2 为什么 `<|bos|>`、`<|eos|>`、`<|im_start|>` 带竖线 `||`，而 `<pad>`、`<unk>`、`<think>` 没有？

**先说结论：这不是 PyTorch 或 `tokenizers` 库的硬性语法规定！**
在模型眼里，任何 Special Token 最终都只是一个整数 ID（`0 ~ 7`），哪怕叫 `<AAA>` 也能正常跑。之所以主流大模型圈形成了这种“有的带 `||`、有的不带”的分层写法，背后有 **2 个非常实在的工程与生态原因**：

1. **核心原因：`<|...|>` 是“防撞车盔甲”，专门隔离系统级控制指令与真实网页/HTML 文本！**
   - 互联网预训练语料里充满了 HTML / XML / Markdown 代码。例如一代用的 `<s>` / `</s>` 在 HTML 里就是真实存在的**删除线标签**（`<s>原价99</s>`）！
   - 如果文章里真的出现了 `</s>`，分词器会直接把它当成**文章结束控制符**，导致模型莫名其妙截断或错乱，也容易遭受 Prompt 注入。
   - OpenAI 从 GPT-2 开始引入 **`<|...|>` 竖线双层括号**（如 `<|endoftext|>`、`<|im_start|>`、`<|im_end|>`，随后被 Qwen / LLaMA-3 / DeepSeek 广泛沿用）：正常人类文章和代码里几乎绝不会自然写出 `<|eos|>` 或 `<|im_start|>`，从而把**底层系统控制信号**和**普通正文**彻底隔离开。
2. **为什么另外两类不加 `||`？（历史约定 + 生态兼容）**
   - **`<pad>` / `<unk>`（传统内部占位符）**：从早期 NLP（Transformer 2017 / SentencePiece）沿袭下来的通用短写法；它们只由代码内部按 ID 填充或兜底，几乎永远不会由用户输入或由模型主动生成，不存在撞 HTML 风险。
   - **`<think>` / `</think>`（内容结构标签）**：由 **DeepSeek-R1 / Qwen3** 确立的新一代行业事实标准。它故意采用成对标签风格（不加 `|`），既方便人类和前端直接阅读、用正则 `<think>(.*?)</think>` 拆分思考区与正文，也能让 `Thymi-2` 无缝兼容开源思考数据集和评测脚本。

> **一句话记忆法**：
> - **`<|...|>`（带竖线）** = 底层系统控制信号（防跟网页 HTML 撞车）；
> - **`<pad>` / `<unk>`** = 传统内部占位符（历史沿用）；
> - **`<think>` / `</think>`** = 推理结构标签（对齐 DeepSeek / Qwen 生态标准）。


---

### 10. 为什么二代新增了 `data/prepare_bin.py`？（一代为什么没有？）

**一句话定位**：[`Thymi-2/data/prepare_bin.py`](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/data/prepare_bin.py) 是二代在“原始文本语料”和“正式训练”之间新增的一道**离线预处理工序**——开训前一次性把多 GB 文本 `.jsonl` 批量编码、用 `<|eos|>` 首尾拼成一条紧凑的 **`uint16` 纯数字二进制长河（`.bin`）**，顺带生成一份极小的 `.meta.json` 统计旁文件。

#### 一代为什么没有它？付出过什么实测代价？
一代省掉了这道工序，直接把 `7.7 GB` 纯文本 `pretrain.jsonl` 扔进 [`FirstLLM_100M_Colab/data/dataset.py`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/data/dataset.py#L65-L91)，让 CPU **一边训练、一边现干 4 件苦活**：
1. 每读 1 条就 `open() / seek() / readline() / close()` 开关一次磁盘文件（509 万次）；
2. 现场 `json.loads()` 解析文本；
3. 现场 `tokenizer.encode()` 实时切词；
4. `collate_fn` 按批内最长补 `0` Padding。

**一代 Colab L4 / A100 实测暴露了三大硬伤**：
- **白烧 1/4 算力（`pad = 23.2%`）**：即便开了动态 Padding，仍有近四分之一显存和算力花在无意义的填充 `0` 上；
- **木桶换短板预警**：一代因为手写 Eager Attention 太慢（L4 `11.9k tok/s`），CPU 现分词勉强藏住了；一旦二代靠 **FlashAttention + `torch.compile`** 把 GPU 拉快 3~4 倍，边训边拆 JSON 现分词立刻就会卡死 CPU、让显卡干等；
- **反复做无用功**：换学习率/优化器重训几轮，同一份 7.7 GB 文本就要被重复解析和分词好几遍。

#### `prepare_bin.py` 的 5 大核心作用（一石五鸟）

| 序号 | 核心作用 | 具体收益 |
|---|---|---|
| **①** | **为 Sample Packing 铺路，Padding 归零** | 每篇文章末尾插 `<\|eos\|>` 首尾相连成数字长河；下一步 `Dataset` 等长切满 2048 块，**`pad` 从 `23.2%` 直降到 `0.0%`**，白捡 **+30% 有效吞吐** |
| **②** | **消灭训练期 CPU/IO 瓶颈** | 训练时零 JSON 解析、零实时分词、零百万次开关文件，直接用 `np.memmap` 按字节偏移秒切现成整数，喂饱高速 GPU |
| **③** | **磁盘体积腰斩 + 恒定低内存流式写盘** | 词表 `32,000 <= 65,535`，用 **`np.uint16`** 存 1 token 仅占 **2 字节**（20 亿 tokens = **4.0 GB**，比一代 7.7 GB JSONL 小一半）；`encode_batch` 开满 Rust 多核并发，`arr.tofile()` 逐批刷盘，处理几十 GB 语料内存只占几十 MB |
| **④** | **一次打包、全系列终身复用** | 同一份 `.bin` 可反复喂给 AdamW vs Muon 消融、不同超参实验，乃至未来的 **`Thymi-v3` Loop Transformer**，严保严格同数据对比且不再重复花时间分词 |
| **⑤** | **输出 `.meta.json` 解锁跨词表 `BPB` 打分** | 边打包边记下总 UTF-8 字节数与总 Token 数，算出 `bytes_per_token`，验证时即可计算公平的 **BPB（每字节比特数）** $\text{BPB} = \frac{\text{val\_loss}}{\ln(2) \times \text{bytes\_per\_token}}$，让 **32k 词表的 `Thymi-2`** 与 **16k 词表的 `Thymi-100M-v1`** 真正同台比高下 |

#### 两个实战防坑备忘
1. **写盘前必须断言 `vocab_size <= 65535`**：超过 65,535 强转 `uint16` 会静默整数回绕，整份数据瞬间报废；
2. **Windows `np.memmap` 句柄锁**：在单测里用 `TemporaryDirectory()` 时，退出目录前需先 `del mm` 释放文件映射句柄，否则 Windows 会报 `WinError 32`。


---

2026/12/22
### 11. `Dataset` 到底叫什么？以及两版 `data/dataset.py` 全面对比

#### 11.1 先正名：`dataset.py` 叫什么？它是“数据处理”吗？

**`Dataset` 中文叫“数据集类”（更形象地说是训练期的“数据读取器 / 取餐窗口”），它不是离线数据清洗本身！**

用一条**餐厅流水线**分清数据链路里 4 个角色的分工：
1. **`download_corpus.py`（采购员）**：从网上把原始文本食材拉回本地；
2. **`prepare_bin.py`（离线数据预处理 / 中央厨房）**：开火前一次性洗菜切菜，把文本压成紧凑的 `uint16 .bin` 标准半成品；
3. **`dataset.py` 里的 `Dataset`（取餐窗口 / PyTorch 标准接口）**：专门对接 PyTorch 训练框架，只需回答两个问题：
   - `__len__()`：“我这一共有多少道题？”
   - `__getitem__(i)`：“给你题号 `i`，立马把第 `i` 道题的 `(X, Y)` 递出来！”
4. **`DataLoader` + `collate_fn`（服务员 + 端盘拼菜）**：负责多线程把单道题装成一盘一盘的 `Batch`（比如一次端 8 道题喂给 GPU）；遇到长短不一的样本（如 SFT 对话）时，`collate_fn` 负责对齐补齐装盘。

---

#### 11.2 两版 `data/dataset.py` 核心对比

对比代码：
- **一代**（[`FirstLLM_100M_Colab/data/dataset.py`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/data/dataset.py)）：实时读 JSONL + 现分词 + 动态 Padding 预训练 + 单轮滑窗 `loss_mask` SFT。
- **二代**（[`Thymi-2/data/dataset.py`](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/data/dataset.py)）：`PretrainBinDataset`（延迟 `memmap` + `pad=0%` 满载无缝切块）+ 多轮双模思考 `SFTDataset` + 64 倍数对齐 `sft_collate_fn`。

##### A. 预训练数据集对比（`PretrainDataset` vs `PretrainBinDataset`）

| 对比维度 | 一代 `PretrainDataset` | 二代 `PretrainBinDataset` | 核心提升 |
|---|---|---|---|
| **① 数据源格式** | 纯文本 `pretrain.jsonl`（7.7 GB） | 离线压好的 `uint16` `pretrain.bin`（约 4.0 GB） | 体积腰斩，训练期彻底免去 JSON 解析与实时分词 |
| **② 单条读取方式** | `__getitem__` 每次 `open/seek/readline/close` + `json.loads` + `tokenizer.encode` | 延迟打开 **`np.memmap(..., dtype=uint16, mode="r")`**，按 `start = idx * seq_len` 零拷贝切 `seq_len + 1` 个整数 | 零百万次开关文件、零实时分词、内存占用极低，多进程 DataLoader & Windows 均安全（附 `close()` 释放句柄） |
| **③ Padding 浪费** | 需要 `collate_fn` 按批内最长补 `0`，实测 **`pad = 23.2%`** | 每条严格满载 `seq_len`（2048），**`pad = 0.0%`**，直接删除预训练 `collate_fn` 和 `loss_mask` | 白捡 **+30% 有效 Token 吞吐**，相邻样本 `y0[-1] == x1[0]` 无缝衔接，1 个 token 不浪费也不重复 |
| **④ 样本数计算** | 预扫描全文件记录 509 万行字节偏移（启动慢、占内存） | 一行公式 **`(os.path.getsize(bin_path) // 2 - 1) // seq_len`** | 毫秒级瞬间启动，绝不越界 |

##### B. 指令微调数据集对比（`SFTDataset` + `collate_fn`）

| 对比维度 | 一代 `SFTDataset` | 二代 `SFTDataset` + `sft_collate_fn` | 核心提升 |
|---|---|---|---|
| **① 多轮 `loss_mask` 机制** | 先拼整段字符串再滑窗搜 `<\|im_start\|>assistant\n`，匹配第 1 次就 **`break`** 并把后面全标 `1` | **逐轮直接编码并同步构造 `loss_mask`**（`system/user` 轮次标 `0`，每轮 `assistant` 前缀标 `0`、主体标 `1`、尾部换行标 `0`） | **彻底根治一代多轮 Bug**（第 2、3 轮用户提问绝不再被错标 `1`），且 100% 免疫用户提问里夹带 `<\|im_start\|>assistant` 的提示词注入 |
| **② 思考模式支持** | 无思考概念，只有纯 `content` | 原生支持 **Hybrid Thinking 双模模板**：有 `"thinking"` 拼 `<think>\n...\n</think>\n`，无 `"thinking"` 按开关拼空 `<think>\n\n</think>\n`（已有 `<think>` 标签不重复套壳） | 同一模型同时学会慢思考与快答，`<think>...</think>` 与正文及 `<\|im_end\|>` 一并算 Loss，无缝对接 `generate()` 思考硬刹车 |
| **③ 批对齐与编译友好** | `collate_fn` 硬编码补 `0` 到本批任意最大长度（如 317、319、321） | **`sft_collate_fn(..., pad_id=0, pad_to_multiple=64)`**，用 `torch.full` 按 `pad_id` 补齐并向上对齐 **64 的倍数** | 避免 SFT 开 `torch.compile` 时因为每批长度各异疯狂触发重编译，同时吃满 GPU Tensor Core |

---

#### 11.3 第二大关完工里程碑（2026/12/22）
- 分词器（[`tokenizer/train_tokenizer.py`](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/tokenizer/train_tokenizer.py)）、二进制打包（[`data/prepare_bin.py`](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/data/prepare_bin.py)）、双数据集（[`data/dataset.py`](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/data/dataset.py)）全部手敲成型并打通端到端测试（`Tokenizer → Dataset → ThymiModel`）。
- **下一大关预告**：第三大关——现代训练引擎（`Fused AdamW` 1D/2D 分组 + `Muon` 可选切换 + `WSD` 调度 + `torch.compile` + 真断点续训 + `BPB` 全维度遥测）。


---

### 12. 二代优化器与学习率引擎 `optim.py` vs 一代全面对比（2026/12/22）

对比代码：
- **一代**（[`FirstLLM_100M_Colab/train_pretrain.py:84-93, 234-238`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/train_pretrain.py#L234-L238)）：在训练脚本里裸调默认 `AdamW(model.parameters(), weight_decay=0.01)` + 写死总步数的 Cosine 退火。
- **二代**（[`Thymi-2/optim.py`](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/optim.py)）：独立抽离的现代优化引擎，内置 **`Fused AdamW` 精调三件套**、**Kimi Moonlight 同款混合 `Muon`**、**`MultiOptimizer` 统一遥控器** 与 **`WSD` / `Cosine` 双模调度器**，预训练与 SFT 无缝复用。

#### 12.1 六大核心维度对比

| 对比维度 | 一代（裸 `AdamW` + Cosine） | 二代（[`Thymi-2/optim.py`](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/optim.py)） | 核心收益与原因 |
|---|---|---|---|
| **① 权重衰减分组** | 一刀切对所有参数施 `weight_decay=0.01`（连 1D `RMSNorm` 都被往 `0` 拽） | **1D / 2D 参数精准分组**：`p.ndim >= 2` 施 `weight_decay=0.1`；`p.ndim < 2`（所有 `Thymi_RMSNorm` / bias）强制 **`0.0`** | 不压坏归一化层缩放系数，同时允许 2D 权重用标准强正则 `0.1` 提升泛化 |
| **② 二阶矩超参 `betas`** | PyTorch 默认 `(0.9, 0.999)`（二阶矩记忆半衰期长达 ~1000 步） | 主流 LLM 标配 **`(0.9, 0.95)`**（半衰期仅 ~20 步） | 遇到梯度尖刺时自适应分母响应与恢复速度快一个数量级，配合 `QK-Norm` 更稳 |
| **③ CUDA 算子融合** | 默认 `fused=False`（逐张量发射上百个零碎小 Kernel） | GPU 自动开启 **`fused=(device == "cuda")`** | CUDA 单核融合更新全部权重，数学结果 0 差异、免费提速（CPU 单测自动回退 `False`） |
| **④ 前沿换芯 `Muon`** | 无 | 新增 **Kimi Moonlight 同款混合 `Muon`**：隐藏层 2D 矩阵走 `Muon`（5 步 Newton-Schulz 正交化 + RMS 匹配），词表与 1D Norm 留给 `Fused AdamW` | 拉齐稀有学习方向、**隐藏层优化器显存直接砍半**（无需二阶矩 `v` 账本）；命令行一键 `--optimizer muon` 即可与 `adamw` 同台消融 |
| **⑤ 学习率调度** | 只有 Cosine（总步数必须提前写死，中途加数据续训很难衔接） | 默认 **`WSD`（Warmup 3% → Stable 82% → Decay 15%）**，同时兼容 `cosine` | 只要还在高学习率平台期，随时续喂新语料无缝衔接；收尾最后 15% 快速退火着陆（还能顺手切入高浓度“退火小灶”语料） |
| **⑥ 接口统一封装** | 无 | **`MultiOptimizer` 二合一遥控器** + `set_lr()` + `name.removeprefix("_orig_mod.")` | 训练循环里 `zero_grad / step / state_dict / load_state_dict` 与单优化器完全一致，且免疫 `torch.compile` 加前缀导致的分错篮子暗坑 |

---

#### 12.2 吃透 `Muon` 的 3 个关键直觉
1. **为什么要做 5 步 Newton-Schulz 矩阵正交化？**
   - 普通梯度矩阵往往在少数“热门方向”上奇异值极大、在很多“冷门但重要的特征方向”上奇异值极小；
   - 5 次极轻量的 `bfloat16` 矩阵乘（`X = a*X + (b*A + c*A@A) @ X`）能瞬间把矩阵的所有奇异值拉齐到 `1.0` 附近，让冷门方向也能大步前进，同时省掉整份二阶矩 `v` 显存。
2. **为什么更新步长要乘 `0.2 * sqrt(max(A, B))`？（Kimi Moonlight 核心发现）**
   - AdamW 的更新步长均方根（RMS）天然约等于 `0.2`，而正交化矩阵的元素 RMS 只有 $\frac{1}{\sqrt{\max(A, B)}}$；
   - 乘上 `0.2 * sqrt(max(A, B))` 后，**Muon 的实际步幅精准对齐 AdamW**，于是可以直接和 AdamW **共用 `lr = 3e-4` 和 `weight_decay = 0.1`**，彻底省去重新找学习率的炼丹成本！
3. **为什么词表（`tok_embeddings` / `lm_head`）和 1D Norm 不能进 `Muon`？**
   - 1D 向量不是矩阵，无法做 2D 正交化；而词表权重每步只有当前 batch 出现的极稀疏几行有梯度，强行整体正交化会破坏稀有词向量，因此业界铁律是 **隐藏层 2D 矩阵走 `Muon` + 词表与 1D Norm 留给 `AdamW`**。


---

2026/12/23
### 13. 二代预训练引擎（`train_pretrain.py` + `tools/train_utils.py`）vs 一代对比 & `/boost` 深度审查踩坑全录

对比代码：
- **一代**（[`FirstLLM_100M_Colab/train_pretrain.py`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/train_pretrain.py)，619 行）：裸 Eager 模式 + `eval_batches=32` 随 `batch_size` 变题 + 现读 JSONL/分词/Padding + 仅 Cosine/AdamW + 单文件大杂烩。
- **二代**（[`Thymi-2/train_pretrain.py`](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/train_pretrain.py) + [`Thymi-2/tools/train_utils.py`](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/tools/train_utils.py)）：通用工具抽离复用 + `torch.compile` + TF32 + 零 Padding 直读 + 固定样本加权验证 & **`BPB`** 跨词表指标 + `AdamW / Muon` 与 `WSD / Cosine` 一键消融 + 可编程调用 `run_pretrain()`。

#### 13.1 两版预训练引擎 7 大核心升级对照

| 对比维度 | 一代 `train_pretrain.py`（619 行） | 二代 `train_pretrain.py` + `train_utils.py` | 核心收益 |
|---|---|---|---|
| **① 代码模块化** | `Tee` / `Sampler` / `atomic_save` / `get_lr` 全堆在 1 个脚本里 | 公共设施抽离至 [`tools/train_utils.py`](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/tools/train_utils.py)，优化器/调度抽离至 [`optim.py`](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/optim.py)，主引擎封装 `run_pretrain()` | 后续 `train_sft.py` 直接复用零重复，且可在本地 3 秒跑通端到端单元测试 |
| **② 编译与硬件加速** | 裸跑 Eager，无 TF32 配置 | **`setup_cuda_perf()` 开 TF32 + `torch.compile(raw_model)`**（支持 `--no-compile` 消融）；Dynamo 实测 **`fullgraph=True` 0 次图打断**（含 `checkpoint_stride=0/1/2`） | 自动融合 `RMSNorm`、`SwiGLU` 等零碎算子，直击一代 MFU `5.9%~9.1%` 瓶颈 |
| **③ 权重存盘洁净度** | 无 `compile` 问题 | 严格遵循 **`raw_model` → 建优化器 → 读断点 → 最后 `torch.compile`**，所有存盘一律走 **`unwrap_model(model).state_dict()`** | 彻底杜绝 `"_orig_mod."` 脏前缀，云端 compile 训出的权重可无缝搬回本地 CPU 聊天加载 |
| **④ 数据流与 Padding** | 需加载 `tokenizer` + `PretrainDataset` + `collate_fn` + `loss_mask`，`pad = 23.2%` | 直连 `PretrainBinDataset` + `drop_last=True`，循环精简为 `for X, Y in pbar:`，**`pad = 0.0%`** | 彻底消灭实时分词与 1/4 无效填充浪费，消除 Epoch 末尾残批触发的多余重编译 |
| **⑤ 验证集与跨词表公平性** | `eval_batches = 32` 随 `batch_size` 变题（换 A100 出现 `+0.08` 假台阶），只有 `val_loss` | **`Subset(..., eval_samples)` 锁死固定考卷 + 按真实 Token 加权平均** + 自动读 `.meta.json` 算 **`val_bpb`** | 换卡调 Batch 考卷 100% 不变；32k 二代可直接用 `BPB` 与 16k 一代科学比智商 |
| **⑥ 优化器与调度** | 写死默认 `AdamW` + `Cosine` | CLI 一键切换 **`--optimizer adamw / muon`**、**`--scheduler wsd / cosine`**、**`--checkpoint-stride 0/1/2`** | 不改一行源码即可在 Colab 跑同数据同种子严格消融实验 |
| **⑦ 断点续训与资源回收** | `sys.stdout = Tee(...)` 退出不还原，未关闭文件句柄 | `finally:` 统一释放 `memmap` 句柄、关闭日志文件并还原 `sys.stdout`；实测 `AdamW` & `Muon` 中断续训**逐比特完全一致（`max_diff = 0.00e+00`）** | 跨平台（Windows/Linux）单测连续跑多轮无 `WinError 32` 与输出串台 |

---

#### 13.2 `/boost` 深度代码审查揪出的 7 个高价值工程暗坑（必看复盘！）

这次让深度审查流程对 `train_pretrain.py` 做了静态分析 + 真跑压测，揪出了 7 个极容易在云端长训时悄悄坑人的隐蔽问题（其中 6 项已当场修复并通过 `tests/test_pretrain.py` 实测验收）：

1. **🔥 GPU 隐形同步瓶颈：`s_loss += loss.item()` 每小步卡顿 16 次（已修复）**
   - **隐患**：在 `accum_steps = 16` 的 micro-batch 循环里直接调 `loss.item()`，每次都会强制 `cudaStreamSynchronize` 让 CPU 等 GPU 停下来交出标量，每优化 1 步白白打断流水线 16 次！
   - **修法**：用留在 GPU 上的 0 维张量累加 `s_loss = s_loss + loss.detach()`，仅在攒满 `micro_count == accum` 时取 1 次 `s_loss.item()` 后 `s_loss.zero_()`，同步开销直降 16×。
2. **🔥 空验证集假 `best.pth` + 末尾残批权重放大（已修复）**
   - **隐患 A**：若 `val.bin` 长度不足 `seq_len + 1`（`n_val == 0`），`evaluate()` 返回 `0.0 / max(1, 0) = 0.0`，瞬间打败 `inf` 误存一份未训练的假 `pretrain_best.pth`！
   - **隐患 B**：不加 `drop_last=True` 且用 `math.ceil` 时，Epoch 末尾只有 1 条样本的残批会被赋予和满批一样的 `1 / accum` 梯度权重（把残批样本放大 `batch_size` 倍），还会触发 `torch.compile` 为新形状重编译。
   - **修法**：`n_val > 0` 才建 `val_loader`、`evaluate()` 无样本时返回 `float("inf")`；训练 `DataLoader` 加 `drop_last=True` 并改用 `len(dataset) // cfg.batch_size`。
3. **🔥 `did_pause` 计时漏扣导致 `tok/s` 假性崩盘（已修复）**
   - **隐患**：旧逻辑仅在 `did_pause and global_step % log_interval == 0` 时重置 `t_window`；一旦 `eval_interval` 不能被 `log_interval` 整除，评估和写盘时间会全算进训练耗时，实测能把 `tok/s` 假性拉低 **4.5 倍**！
   - **修法**：评估/存盘前记 `t_pause = time.perf_counter()`，结束后只要 `did_pause` 为真就精准平移 `t_window += time.perf_counter() - t_pause`。
4. **🔥 第 1 步 `torch.compile` 编译耗时污染第 20 步吞吐 + 重复平均第 1 步（已修复）**
   - **隐患**：`global_step == 1` 打完日志后没清空窗口，导致第 1 步长达 30~90 秒的首次 Triton 编译时间被算进第 `log_interval` 步，且第 1 步指标被统计了两次。
   - **修法**：清空条件改为 `if global_step % cfg.log_interval == 0 or global_step == 1:`，第 2 步起立即进入纯净稳态测速。
5. **🔥 跨设备续训时 `optimizer.load_state_dict` 悄悄覆盖 `fused` 标志（已修复）**
   - **隐患**：PyTorch 的 `load_state_dict` 会把旧断点里存的 `group["fused"]` 原样覆写回来——若把 CPU 断点（`fused=False`）搬去 CUDA 续训，会悄无声息地关掉 Fused AdamW！
   - **修法**：加载完断点后显式遍历 `optimizer.param_groups`，刷新 `g["fused"] = device.startswith("cuda")`。
6. **🔥 间隔为 `0` 除零崩溃 + 看板缺少 `run_start / eval_final` + 已完工断点重复覆写（已修复）**
   - 给 `eval_interval / save_interval` 补上 `> 0` 护栏防 `ZeroDivisionError`；补回 `run_start` 与 `eval_final` 对齐一代 `plot_metrics.py` 看板结构；用 `last_saved_step = global_step` 和 `last_eval_step` 避免重复验证和重跑已完工断点时白覆写文件。
7. **⚠️ 留存的两条硬件/参数边界备忘（后续实训注意）**
   - **BF16 优先，FP16 需配 `GradScaler`**：当前训练循环面向 L4 / A100 的 **`bfloat16`**（无需 `GradScaler`）；若未来切到老 T4 卡用 `float16`，必须补上 `torch.amp.GradScaler`（且兼容 `MultiOptimizer` 遍历子优化器）。
   - **`--max-steps` 仅用于短时测速，别用来分段长训**：因为 `total_steps = min(total_steps, max_steps)` 会缩短学习率曲线总长度，正式长训应靠 `save_interval` + 断网续训跑完全程；另在 `seq_len=2048` 下注意力 FLOPs 约占 `6N` 的额外 36%，沿用 `6N` 公式算出的 `MFU%` 属于偏保守下界（便于直接对标一代）。

---

#### 13.3 第三大关（预训练全链路）完工里程碑（2026/12/23）
- 预训练全链路（`Model` + `Tokenizer` + `prepare_bin` + `PretrainBinDataset` + `optim` + `train_utils` + `train_pretrain`）全部手敲完毕，并经 **`tests/test_pretrain.py`** 验证 `AdamW + WSD` / `Muon + Cosine` 双优化器断点续训、`BPB` 指标、干净权重重载及空验证集防呆全部绿灯通关！


---

2026/12/24
### 14. 二代双模思考 SFT 引擎 `train_sft.py` vs 一代对比 & 开源训练代码生态备忘

对比代码：
- **一代**（[`FirstLLM_100M_Colab/train_sft.py`](file:///c:/Users/DELL/Desktop/LLM/FirstLLM_100M_Colab/train_sft.py)）：无验证集盲训 + 假断点续训（不跳过已读样本）+ `strict=False` 松散加载 + 裸默认 `AdamW` + 单轮 `loss_mask`。
- **二代**（[`Thymi-2/train_sft.py`](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/train_sft.py)）：独立 SFT 验证集与 `sft_best.pth` + `ResumableRandomSampler` 真续训 + `strict=True` 严检 + 64 倍数对齐 + 双模思考模板 + `Fused AdamW` 1D/2D 分组 + `torch.compile` + `/boost` 全套工程护栏。

#### 14.1 两版 SFT 引擎 7 大核心对比

| 对比维度 | 一代 `train_sft.py` | 二代 `train_sft.py`（`Thymi-2`） | 核心收益 |
|---|---|---|---|
| **① 独立 SFT 验证集** | **无**（盲训 2 轮，完全不知道是否过拟合、哪一步最好） | 新增 `--val-data` + **`evaluate_sft()`**（按**有效助手回答 Token 数 `loss_mask.sum()`** 加权平均），刷出新低自动存 **`sft_best.pth`** | 精准抓到 SFT 最佳泛化点，防止过拟合把预训练底座背傻 |
| **② 断点续训真实性** | **假续训**：断网后只恢复 `step`，仍从 `Epoch 1` 配 `shuffle=True` 重刷已学过的样本 | **真续训**：复用 `ResumableRandomSampler`，存 `epoch / step / samples_consumed / best_val_loss`，精准跳过已读样本 | 断网重连绝不重复背旧题导致局部过拟合 |
| **③ 权重加载校验** | `load_state_dict(..., strict=False)` | **`strict=True`** 严格加载预训练底座（二代词表第 1 天即含 `<think>`/`</think>`，底座与 SFT 100% 同构） | 手滑传错配置或带 `_orig_mod.` 脏权重时当场报错拦住，绝不静默载入乱码 |
| **④ 思考模式与多轮** | 仅单轮纯文本，多轮会误标第 2 轮用户输入为 `1` | 原生对接多轮同步 `loss_mask` + **`use_think_template=True`** 双模思考模板（慢思考 `<think>...</think>` + 快答 `<think>\n\n</think>`） | 同一模型同时学会深度草稿推理与快速直答，多轮对话无污染 |
| **⑤ 编译与批对齐** | 裸 Eager，每批长度随机（如 317、319、321） | 接入 `torch.compile` + TF32，并配 **`sft_collate_fn(..., pad_to_multiple=64)`** | 长度归并到 64 倍数大幅减少重编译次数，兼顾 Tensor Core 效率与 SFT 速度 |
| **⑥ 优化器与 GPU 同步** | 裸调默认 `AdamW(weight_decay=0.1)`，每小步调 `loss.item()` 卡同步 | 复用 `build_optimizer`（1D 零衰减 + 2D `0.1` + `betas=(0.9, 0.95)` + `fused=True`）；`s_loss` 放 GPU 累加、满步取 1 次 `.item()` | 保护 1D Norm 与预训练表征，消除梯度累积期无谓同步停顿 |
| **⑦ 工程护栏与可测性** | 无 `Ctrl+C` 急救、退出不还原 `stdout`、无法本地自动单测 | 抽成 `run_sft()` + `drop_last=True` + `did_pause` 扣时 + 跨设备恢复 `fused` + `Ctrl+C` 急救 + `finally:` 清理，配 **`tests/test_sft.py`** 3 秒全链路验真 | 代码健壮、可维护，单测直接验证底座加载、续训与权重重载 |

---

#### 14.2 顺记：为什么大厂只放模型结构、真正的“开源训练源码”去哪看？

1. **为什么 Qwen3.8 / DeepSeek-V4.1 / Kimi-K3 / GLM-5.3 只有 `modeling_*.py`？**
   - 大厂开源以 **Open-Weights（开源权重）** 为主：`modeling_*.py` 是推理加载权重的刚需，而内部万卡训练框架（Megatron-LM 3D 并行、私有数据清洗管线、RL 集群调度）既属商业机密，又 90% 都在处理分布式通信，并不适合单卡学习。
2. **单卡/小集群最值得参考的 4 类顶级开源训练源码标杆**：
   - **预训练极限提速派**：Keller Jordan **`modded-nanogpt`** & Karpathy **`nanochat / llm.c`**（咱们 `Thymi-2` 的 `uint16 .bin + memmap`、`Muon`、`torch.compile` + 零同步 `s_loss`、`WSD` 正出自这条脉络）；
   - **真·全链路开源大模型**：AllenAI **`OLMo-2`** & HuggingFace **`SmolLM / nanotron`**（从数据配方、分词器到预训练/SFT/DPO/RLVR 全开源）；
   - **现代 SFT / 偏好对齐派**：PyTorch 官方 **`torchtune`**、HuggingFace **`TRL`**、**`LLaMA-Factory`**（逐轮 `loss_mask`、长度分桶、`SimPO / DPO` 核心参考）；
   - **推理强化学习（GRPO / RLVR）派**：HuggingFace **`open-r1`** & 字节 **`verl`**（后续手写 ~50 行极简 `GRPO` 打磨 `<think>` 推理的直接蓝本）。


---

2026/12/25
### 15. `Thymi-2` 10B 上线前全量代码审计与一步到位修复全录（8 P0 + 12 P1）

在正式把 `Thymi-2 (120.94M)` 推上 Google Colab A100/L4 开炼 **10B Tokens × Muon × WSD** 之前，按 **模型与配置 / 数据与分词器 / 优化器与训练引擎 / Colab 启动台** 4 条战线做了一次全量深度审计与并行修复，并经独立回归验收 **12/12 单测全绿（总耗时 `72.99s`）+ 6/6 入口 `--help` 全过 + 全量跨模块契约实测通过**。

#### 15.1 按模块汇总：8 项 P0 阻断修复 + 12 项 P1 隐患闭环

| 模块 | P0 必改修复（8 项） | P1 隐藏隐患修复（12 项） |
|---|---|---|
| **① 模型与配置**<br>(`config/thymi_config.py`, `model/thymi.py`) | • **P0-5 `Attention.forward` 因果与编译双修**：`past_kv is None` 恒传静态 `is_causal=True` 根除动态长度 `SymBool` 编译回退；`past_kv` 非空且 `T_q > 1` 构造右下对齐布尔因果 `attn_mask`，因果泄露由 `0.1170` 降至 `0.0`。<br>• **P0-7 `generate()` `B > 1` 冻结已完结样本**：`force_close` 叠加 `& (~finished)`，命中 EOS 后不再继续续写或在 EOS 后强插 `</think>`。<br>• **P0-8 RoPE 越界强检**：`ThymiModel.forward` 拦截 `T == 0` 及 `start_pos + T > max_seq_len` 抛 `ValueError`，消除越界静默广播。 | • **P1-11 配置校验与开关接入**：新增 `ModelConfig.rotary_dim` 及正偶数/正值校验、`TrainConfig.__post_init__`；`zero_centered_norm` / `use_qk_norm` 真正接入 `ThymiModel`；抽出 `estimate_parameters()` 修准 `attention_bias=True` 与 `use_qk_norm` 全部 8 种组合参数对账。<br>• **P1-12 推理精度与极端采样边界**：`_apply()` 保护 `cos/sin` 在 `model.to(bf16)` 下维持 fp32（`err < 1e-5`）；`_chunked_cross_entropy` 无 mask 时分母按 `(t != -100)` 统计；`generate()` 拦截空 prompt、负数 `max_new_tokens`/`top_k`/`repetition_penalty`、极小正温度，自动切 `eval()` 并在 `finally:` 恢复；补向量化 `repetition_penalty` 与 Prefill `last_only=True`。 |
| **② 分词器与数据管线**<br>(`tokenizer/train_tokenizer.py`, `data/download_corpus.py`, `data/prepare_bin.py`, `data/dataset.py`) | • **P0-1 10B 流式下载韧性与原子写盘**：`open_hf_stream` 区分 `StopIteration` 与网络/HTTP 异常，记录 `raw_seen` 做最多 8 次（上限 60s）指数退避重连 + `ds.skip()`；`stream_to_bin` 清旧 `.meta.json`、写 `.tmp` 原子替换，未达 `target_tokens`（且无 `--allow-short`）删 `.tmp` 抛 `RuntimeError`。<br>• **P0-2 中文 BPE 防 OOM + 先验后存**：默认抽样收口至 `--sample-docs 40000 --sample-max-chars 4000 --sample-max-bytes 200000000`（~200 MB UTF-8 封顶，杜绝 30 万长文 45–100+ GB 内存爆炸）；`save_and_test` 改为先校验 8 个 Special ID(0..7) 及无损编解码断言，通过后再 `.tmp` 原子落盘。 | • **P1-4 防 Special Token 污染**：`download_corpus.py` 与 `prepare_bin.py` 编码正文前开启 `tokenizer.encode_special_tokens = True`，避免字面 `<\|eos\|>`/`<\|im_start\|>`/`<think>` 伪造边界。<br>• **P1-7 `sft_collate_fn` 上限封顶**：新增 `max_seq_len` 参数（`aligned = min(aligned, max_seq_len)`）防非 64 倍数 RoPE 越界；`SFTDataset` 截断改 `[:max_length + 1]` 吃满全长。<br>• **P1-8 `SFTDataset` 边界修复**：跳过空行、弹出 EOF 哨兵（`ds[-1]` 正常/`ds[len]` 抛 `IndexError`）、改 `content.lstrip().startswith("<think>")`、整段编码 `prefix + body` 消除前导 `\n` BPE 错位。<br>• **P1-9 `PretrainBinDataset` 与 JSONL 容错**：补负数/越界 `IndexError`、奇数字节校验、PID fork 检测重开 `memmap`、`close()` 显式关闭 `_mmap`；`read_texts` 支持 `max_samples<=0` 与非 dict 过滤。<br>• **P1-10 流式混洗与统计修正**：`ds.shuffle(seed, buffer_size=2000)` 独立种子（`123+i` vs `42+i`）消除维基排序偏差与分词器样本重叠；按语种配 `chars_per_tok`（中 2.0 / code&math 3.5）；`next_report` 改 `while`。 |
| **③ 优化器与训练引擎**<br>(`optim.py`, `tools/train_utils.py`, `train_pretrain.py`, `train_sft.py`) | • **P0-3 Drive FUSE 写盘与日志保活**：`atomic_save(..., backup=True, retries=3)` 改为显式写 `.tmp` + `flush()` + `os.fsync()` + 指数退避重试 + 失败清理 `.tmp` + 保留 `.bak` 双槽备份；`Tee` 对文件流捕获 `OSError` 降级保活并转发主终端属性。<br>• **P0-4 NaN/Inf 熔断与合法 JSONL**：`optimizer.step()` 前强检 `isfinite(loss/gnorm)`，非有限值跳过更新并记 `nan_skip`，连续 10 步安全中止且禁止保存污染权重；`sanitize_json` + `allow_nan=False` 保证严格 RFC-8259 JSONL。<br>• **P0-6 跨设备 `fused` 续训修复**：新增 `patch_optimizer_fused()` 在 `optimizer.load_state_dict` **之前**递归修正断点内 `fused` 字段，彻底避免 `step` 滞留 CPU 崩溃。 | • **P1-5 精度与设备规范**：统一 `str(device).startswith("cuda")` 及 `torch.device(device)` 卡号索引；CUDA 下 `dtype="float16"` 显式抛 `ValueError` 拦截无 `GradScaler` 静默失真。<br>• **P1-6 `--max-steps` 解耦与极小数据集护栏**：`total_steps` 恒按全量数据集计算（`--max-steps` 仅作早停上限），消除分段续训 LR 跳变；`len(dataset) < batch_size * accum_steps` 直接 `assert`。<br>• **P1-8 SFT 训练引擎加固**：`train_sft.py` 传入 `max_seq_len`、跳过全 0 `loss_mask` 微批、零额外显存精确按 `ans_toks` 加权梯度累积（`bs=2×1` vs `1×2` `max_diff=2.49e-07`）；`evaluate`/`evaluate_sft` 用 `unwrap_model`；SFT CLI 默认关 compile（提供 `--compile`）。<br>• **优化器护栏与 10B 采样器减负**：`Muon` 严格仅路由 `p.ndim == 2 and layers.*`、`MultiOptimizer.load_state_dict` 校验结构、`get_lr` 校验调度器与 WSD 退火分母；`ResumableRandomSampler` 改 `int32` 分块切片（10B `4,882,812` 实测 Python 堆峰值 **`223.5 MB → 2.62 MB`，降幅 `98.8%`**，耗时 `0.22s`）。 |
| **④ Colab 启动台与工程卫生**<br>(`colab_train.ipynb`, `requirements.txt`, `.gitignore`) | • **P0-1/P0-2 Cell 3 零吞错与强校验**：清除全部 `!python ... \| tee`，新增 `run_logged()` 实时转发并落盘、非零退出立即抛 `RuntimeError`；阶段 3A 对齐 `--sample-docs 40000 --sample-max-chars 4000 --sample-max-bytes 200000000` 并校验词表 32000 & `<\|eos\|>==3`；阶段 3B `has_all_bins()` 强校验 `.meta.json` 的 `total_tokens` 达标且字节数精确等于 `total_tokens * 2`。<br>• **P0-3 Drive FUSE 强制刷盘**：Cell 5 `finally:` 与 Cell 7 在 `runtime.unassign()` 前强制 `drive.flush_and_unmount()`，防截断未传完的云端权重与日志。 | • **P1-1 Cell 1/2/3 防护与词表三级兜底**：Cell 1 `git clone/pull` 强校验退出码；Cell 2 带版本下限安装并在 Cell Python 进程直接 `assert` 原生 BF16 (`SM>=8`) 与 `PyTorch >= 2.5`（阻断“全部运行”）；Cell 3 顶部即建齐全部目录，词表恢复按 `DRIVE_TOK → DRIVE_CKPT_TOK → LOCAL_TOK` 三级兜底。<br>• **P1-2 Drive 余量与 `stderr` 归档**：Cell 3 冷备阈值提至 `>= 28.0 GiB` 并先清云盘残片；Cell 5 捕获子进程 `stderr` 实时过滤 `\r` 进度噪音并将完整 LF/CRLF Traceback 落盘 `logs/train_stderr.log`，`start_new_session=True` 单次 `SIGINT` 优雅保存紧急断点。<br>• **P1-3 内核零预占显存与 Cell 6 清理**：Cell 4/5 移除 `import torch` 改用 `nvidia-smi` 查显存；Cell 6 改 `map_location='cpu', weights_only=True` 加载并 `del raw` + `empty_cache()`，补无断点提示与 `ckpt/tokenizer.json` 兜底；`requirements.txt` 注释掉零引用 `matplotlib`，`.gitignore` 补齐 `Thymi-2/{ckpt,logs,data/processed}/`。 |

#### 15.2 核心实测验收指标（2026/12/25）

- **全套单测（`Thymi-2/`，`PYTHONPATH=.`）**：**12/12 PASS（总计 `72.99s`）**——涵盖 `test_rmsnorm` / `test_rope` / `test_attention` / `test_block` / `test_model` / `test_tokenizer` / `test_download_corpus` / `test_prepare_bin` / `test_dataset` / `test_optim` / `test_pretrain` / `test_sft`。
- **关键运行期指标**：
  - `config/thymi_config.py`：精确参数量 **`120,937,984 (120.94M)`**，与 `ThymiModel.count_parameters()` 在全开关 8 种组合下 100% 一致；
  - `torch._dynamo.explain`：预训练定长 `checkpoint_stride=0` 与 `2` 均为 **1 graph, 0 graph breaks**；动态 `T=[64, 128, 192]` **0 SymBool 报错**；
  - PyTorch 2.6+ 兼容：实测 `torch 2.14.0` 默认 `weights_only=True` 加载 `pretrain_last.pt`（AdamW & Muon）与 `pretrain_best.pth` 直接通过；
  - 10B 规模采样：`ResumableRandomSampler(4_882_812, seed=42)` 耗时 **`0.22s`**、Python 堆峰值 **`2.62 MB`**（较原 `223.5 MB` 降低 **`98.8%`**）；
  - `colab_train.ipynb`：nbformat 4.4 / 8 cells JSON 合法、7 个代码单元去 magic 后 AST 全通过，Cell 2/4/5 内核零 `torch` 导入、Cell 3 零 `| tee`、Cell 5/7 `flush_and_unmount` 严格先于 `unassign`。


---

2026/12/25
### 16. Colab 10B 实战排雷全记录 & L4 同卡首测战报（`Thymi-2` 正式点火）

在真正把 10B 语料管线与 `Thymi-2 (120.94M)` 推上 Google Colab 真机实战的过程中，接连踩中并根治了 5 个只有**真网 + 真 Colab 容器**才会暴露的底层工程坑，同时拿下了二代在 L4 上的首份满血实测数据：

#### 16.1 实战排雷 5 连击

1. **旧版 30 万长文中文 BPE 现场 OOM-Kill（退出码 137）**
   - **现象**：浏览器误用旧版 Cell 3（30 万条 × 最长 5 万字）在 83 GB 内存的 A100 上把 Rust `BpeTrainer` 打爆强杀，且旧版 `!python ... | tee` 吞掉了 137 退出码。
   - **根治**：将抽样默认收紧至 `--sample-docs 30000 --sample-max-chars 4000 --sample-max-bytes 100000000`（~100 MB UTF-8 封顶，实收 `20,587` 条），在 51 GB 高 RAM CPU 上不到 2 分钟丝滑训完 32k 词表（`0..7` 特殊符零错位、`2026` 单数字切分、无损往返通过、平均 **`4.457 bytes/tok`**）。
2. **`opencsg/chinese-cosmopedia` 超大单 RowGroup Parquet 触发 `datasets` 51 GB 瞬间内存爆炸（`exit=-9`）**
   - **现象**：切到 51 GB 高 RAM CPU（`0.26` 点/小时）后，`download_corpus.py` 在吐出第 1 批进度前就被内核 `SIGKILL (-9)` 秒杀，甚至因 1~2 秒内瞬间被杀回收导致 Colab 5 秒监控折线图依然平贴在 `1.7 GB`。
   - **根因实锤**：经远程逐源内存画像发现，`opencsg/chinese-cosmopedia` 单片 Parquet 压缩 **`1.16 GB`**、解压 **`2.23 GB`**（超 2 GiB 32-bit Arrow 字符串偏移上限）且 **`num_row_groups = 1`**（269,551 行塞在同一块）；`datasets` 底层 `pyarrow.dataset.ParquetFileFormat.to_batches()` 默认 `batch_size = row_groups[0].num_rows`，触发数十 GB C++ 级内存爆炸。
   - **根治（`223c186` & `5f64b21`）**：
     - 为 `cosmopedia_zh` 新增 `_open_direct_parquet_stream()`，改用 `fsspec + pyarrow.parquet.ParquetFile.iter_batches(batch_size=512, columns=['text'])` 直读 + 分片级确定性洗牌 + 行级断点退避重连 + 每片 `pa.default_memory_pool().release_unused()`（在 7.7 GB VPS 实测 5 源真流稳态 RSS 仅 **`2.10 GB`**）；
     - 常规流 `shuffle_buffer` 从 `2000 → 64`（仍全局打乱 Parquet 分片顺序，缓冲内存降 31 倍）并加 `columns=['text']` 下推；同时自动拦截误填的非 ASCII `HF_TOKEN` 占位符。
   - **10B 备料战果**：用 51 GB 高 RAM CPU 仅花 **`~0.9` 计算单元**、约 2.5 小时零中断拉完 **`10,000,000,744` Tokens**（`8,371,511` 篇完整长文、`44.57 GB` UTF-8、`18.63 GiB uint16 .bin`），5 源配比精确到小数点后四位——`edu_zh 35.0001%` / `cosmopedia_zh 29.9999%` / `wiki_zh 5.0000%` / `code 14.9999%` / `math 15.0000%`；独立头部 `val.bin` `4,096,444` tok（`4.550 bytes/tok`），经 `drive.flush_and_unmount()` 完整冷备至 Google Drive（后续换卡只需 ~2 分钟秒拷）。
3. **VPS `google-colab-cli` 高阶 GPU 固定 30 秒 `HTTP 503` vs 网页端路由差异**
   - **实测**：在 `la-vps-01` 上通过 `gcloud ADC`（`--auth=adc`，避开无头 Ubuntu 缺桌面 keyring 存不住 OAuth token 的问题）申请 **CPU 2 秒即就绪**，但申请 `A100 / G4 / L4` 均卡满 30.3 秒返回 `HTTP 503`（`colab-cli` 旧 `/tun/m/assign` 接口与浏览器网页端走不同后端通道与超时策略）。
   - **纪律**：切忌对 503 写死循环重试（易触发 Google `outcome: 5` 账号风控）；直接用浏览器端 Colab Pro 的 **后台运行（Background Execution）** 点火后合盖挂机即可，稳定且零风控。
4. **Jupyter/Colab 中 `subprocess.run` / 未捕获 `stdout` 的 `Popen` 静默吞输出（`e997389`）**
   - **现象**：Cell 4 跑 `subprocess.run(...)` 时子进程把 `stdout` 写到容器隐藏终端 fd 1 而不刷到浏览器格子，导致 4~6 分钟全程空白看似卡死（实际已在正常写 `logs/probe/train_pretrain.log`）。
   - **根治**：Cell 1/2 显式捕获打印；Cell 4 改用 `run_stream()` 逐行转发；Cell 5 改用 **双管并发**（后台线程实时转发 `stdout` 到页面 + 主线程实时转发并去 `\r` 归档 `stderr` 到 `logs/train_stderr.log`），彻底兼顾实时可见与防管道死锁。
5. **Jupyter 顶层 `nonlocal` 作用域报错 & 校验方式升级（`39cf376`）**
   - **现象**：`ast.parse()` 只检语法树不检作用域绑定，导致 Cell 5 顶层 `def _drain_stderr(): nonlocal line_buf` 逃过 AST 检查在 Colab 现场报 `SyntaxError: no binding for nonlocal 'line_buf' found`。
   - **根治**：改为可变状态字典 `err_state = {'buf': ''}`（零 `nonlocal`/`global`），以后检验 Notebook 代码单元统一改用 **`compile(code, '<cell>', 'exec')`** 做完整符号表编译校验。

---

#### 16.2 二代 L4 同卡首测战报（`Thymi-2` 120.94M vs 一代 `Thymi-100M-v1`）

| 观测维度 | 一代 L4 基线 (`Thymi-100M-v1` · 100.4M · seq=512 · 16k词表) | 二代 L4 `bs=8×16` (`Thymi-2` · 120.94M · seq=2048 · 32k词表) | 二代 L4 `bs=16×8`（最终点火配置） | 对比结论 |
|---|---|---|---|---|
| **有效吞吐 (`tok/s`)** | `11.9k tok/s` | `32.5k tok/s` | **`33.0k tok/s`**（`7.95s/步`） | **2.77×**（叠加 4× 长上下文与 +20% 参数，有效算力输出约 **~3.7×**） |
| **MFU 利用率** | `5.9%` | `19.5%` | **`19.8%`**（含 `seq=2048` 注意力 FLOPs 真实约 **`~27%`**） | **3.36×**，已逼近 L4 72W 功耗/300GB/s 带宽墙 |
| **Padding 浪费** | `23.2%` | `0.0%` | **`0.0%`** | 彻底归零 |
| **Data 等待占比** | `0.1%` | `0.1%` | **`0.0%`**（20GB `memmap` 零拷贝） | 零 I/O 瓶颈 |
| **峰值显存 (`vram`)** | `11.7 GB`（`bs=32×512` OOM） | **`9.3 / 22.0 GB`** | **`17.0 / 22.0 GB`**（`ckpt_stride=0`） | Chunked CE + FlashAttn + Muon 显存压榨极强，无需重算稳跑 `16×8` |
| **跨批等价实测** | — | step 10 `10.5115` / step 20 `10.4905` | step 10 **`10.5115`** / step 20 **`10.4905`** | 小数点后四位完全一致，随时可与 A100/G4 无缝接力 |

- **最终点火配置**（已同步固化到 [colab_train.ipynb](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/colab_train.ipynb)）：`opt=muon` + `sched=wsd` + `bs=16×8`（`262,144 tok/step`，共 `38,146` 步）+ `ckpt_stride=0` + `TQDM_DISABLE='1'` + 每 300 步双槽 `.bak` 断点 + 每 500 步固定 1,024 块 `val_bpb` 验证。


---

2026/12/26
### 17. A100 接力狂飙实录、Drive 日志同步根治与现代后训练前两棒就绪

#### 17.1 根治 Colab Drive 日志不随断点实时刷新的 FUSE 暗坑（`c2df29d`）
- **现象**：昨晚 L4 跑训时，每 300 步 `ckpt/pretrain_last.pt` 都能立刻在 Google Drive 看到更新，但同在软链里的 `logs/train_pretrain.log` 和 `logs/metrics.jsonl` 一直停滞不刷新。
- **根因**：Google Drive 的 FUSE 挂载（`drivefs`）只在文件句柄 **`close()`（触发 `FUSE_RELEASE`）** 时才会向云端提交上传；`atomic_save()` 每次写完立即关闭替换所以实时上云，而日志句柄此前全程常开不关，既看不到实时进展，遇强断还有丢日志风险。
- **修复**：
  - [tools/train_utils.py](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/tools/train_utils.py)：将 `Tee.streams` 改为可变 `list` 并增加 `None`/`ValueError` 防护；新增 `sync_log_file()`（执行 `flush → os.fsync → close → append 重开` 主动触发 Drive FUSE 上传）。
  - [train_pretrain.py](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/train_pretrain.py) & [train_sft.py](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/train_sft.py)：在每次存断点、开局验证、定期验证后调用 `sync_logs()`，让日志与断点同步实时落盘云端。

---

#### 17.2 L4 → A100-SXM4-40GB 无缝跨卡接力 & 压榨实测战报

次日早上成功抢到 **NVIDIA A100-SXM4-40GB**，从昨晚 L4 留下的 `step 2,100` 真断点无缝续训。遵循**保持等效总批恒为 `128`（`262,144 tok/step`、`38,146` 总步数）**的跨卡续训铁律，将微批翻倍拉满为 **`bs=32×4`、`ckpt_stride=0`**，并将存断点间隔放宽至 `--save-interval 600` 避开高频 Drive I/O 拥堵：

| 对比维度 | 二代 L4 (`bs=16×8`) | 二代 A100-40GB (`bs=32×4`) | 提升 / 说明 |
|---|---|---|---|
| **有效吞吐 (`tok/s`)** | `33.0k tok/s` (`7.95s/步`) | **`153.5k ~ 154.7k tok/s`**（`1.70s/步`） | **4.68×**（较一代 L4 `11.9k` 暴涨 **13.0×**！） |
| **MFU 利用率** | `19.8%` | **`35.7% ~ 36.0%`**（含 `seq=2048` 注意力真实约 **`~50%`**） | 对 120M 小模型属顶级压榨 |
| **峰值显存 (`vram`)** | `17.0 / 22.0 GB` | **`32.2 / 39.5 GB`**（81.5% 黄金水位） | 精准命中由 L4 实测线性外推的 `~32.4 GB` |
| **瓶颈监控** | `data=0.0%`, `pad=0.0%` | **`data=0.1%`, `pad=0.0%`** | 全链路零等待、零填充浪费 |
| **每 1B 语料 CU 成本** | `~2.1 CU/h ÷ 0.119B/h ≈ 17.7 CU/B` | **`9.59 CU/h ÷ 0.555B/h ≈ 17.3 CU/B`** | **A100 不仅快 4.7 倍，按每 B 语料算反而比 L4 还省算力点数！** |

- **实时收敛里程碑（20:28 截屏记录）**：
  - 已稳跑至 **`step 26,240 / 38,146`（`seen = 6.879B`）**，尚处于 `lr = 3.00e-04` 的 WSD 平台期（第 `32,424` 步才进入最后 15% 退火跳水期）；
  - 训练 `loss` 已压至 **`2.54 ~ 2.57`（`ppl = 12.7 ~ 13.0`）**，梯度范数 `gnorm = 0.45`（`clip 0%`），曲线丝滑无抖动，预计次日凌晨 `~02:05` 跑满全量 **10B Tokens** 毕业（`177.24 CU` 刚好跑满 10B 并留出 ~12 CU 给后训练三件套）。
- **信息论实测笔记：为什么第 2,500 步训练 `loss=3.18` 而验证 `val_loss=3.25`？**
  - 并非过拟合（1 Epoch 预训练仅看了 6.5% 语料，每条样本只见过 1 次）；
  - 核心根因在于压缩率差异：固定验证考卷 `val.bin` 平均 **`4.550 bytes/tok`**，略高于训练集大盘 **`4.457 bytes/tok`**（`+2.08%`）。在每字节信息熵 `bpb` 完全一致的前提下，单算 per-token loss 验证集天然高出：`3.18 × (4.550 / 4.457) = 3.246 ≈ 3.25`——这也直接印证了二代引入 **`val_bpb`** 做跨语料公平标尺的价值。

---

#### 17.3 告别一代“敷衍式后训练”：二代后训练 4 棒蓝图与前两棒落地

复盘一代后训练短板（仅用 5 万条 2023 年机翻单轮 `alpaca-zh`，满屏翻译腔与 GPT 拒答模板，零多轮、零思考链、零偏好对齐与 RLVR），二代正式规划 **4 棒完整现代后训练流水线**：`现代双模 SFT` → `双模对话与 25 题固定评测台` → `免参考单模型 SimPO 偏好对齐` → `极简 GRPO 规则奖励强化学习（RLVR）`。今日趁 A100 炼底座，已亲手完成前两棒并全部通过单测与实网验证：

1. **第一棒：现代中文双模思考 SFT 数据管线（[data/download_sft.py](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/data/download_sft.py) & [tests/test_download_sft.py](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/tests/test_download_sft.py)，`bfa4c2a`）**
   - **实地摸底 HF 排掉 3 个深坑**：
     - 排除 `gated: auto`（匿名 `401`）的 `BAAI/Infinity-Instruct`；
     - 挖出 `opencsg/smoltalk-chinese` 仓库底下的隐藏宝藏——官方 `default` 配置只绑了 1 个文件（`advice-seeking.parquet`），实际藏着 **19 个按能力分类的原生多轮中文 Parquet（共 `1.03 GB`）**，遂改用 `fsspec + pyarrow.parquet.ParquetFile` 显式直读 10 个精选能力分片；
     - 实测发现 `Magpie-Align/Magpie-Qwen2-Pro-200K-Chinese` 含 ~4% `unsafe` 样本，强制启用 `llama_guard_2 == "safe"` + `input_quality in ("good", "excellent")` 双筛。
   - **5 源黄金配方（默认 10 万条，`98k` 训练 + `2k` 零泄露分层验证）**：
     - **35% 慢思考核心**：`Congliu/Chinese-DeepSeek-R1-Distill-data-110k`（Apache-2.0，自带分离的 `reasoning_content` + `content` + `score >= 8`，92% `<= 1800 tok`）；
     - **45% 现代中文多轮快答**：`opencsg/smoltalk-chinese` 10 大能力分片（日常闲聊 `everyday`、3 轮建议、百科问答、字数格式约束 `format-constrain`、总结、写作、代码、小学应用题 `math23k_zh_fixed`、推理、少量安全边界 `safe`）；
     - **15% 人类校验地道中文**：`m-a-p/COIG-CQIA` 11 个简体非财报子集（去 AI 味）；
     - **4% 精悍指令补充**：`Magpie-Qwen2-Pro-200K-Chinese` 高质安全精筛；
     - **~1% 专属 `Thymi-2` 身份与防幻觉样本**：内置多场景快答/慢思考/多轮组合，根治自我介绍精神分裂与实时/虚构题瞎编；同时预留 **`--extra-sft`** 万能本地 JSONL 接口（兼容 4 种格式，留给后续灌入个人专业课笔记问答卡片）。
   - **4 道洁癖护栏 & 实网验收**：拦截 8 控制符注入 + 精准正则清洗别家模型自称（不误杀科普里的 GPT/DeepSeek 讨论）+ 非标点复读拦截 + 真 32k 分词器 `<= 2048` 严格丢弃（绝不截断 `</think>` 与 `<|im_end|>`）+ 按首问去重键零泄露分层切分；单测抓出并修复 Python 3.14 `argparse` 帮文单 `%` 转义报错（`2% → 2%%`）；在 `la-vps-01` 完成全部 **14 个真实 HF 端点实网冒烟（`28.9s` 零报错，慢思考 `35.2%`、多轮 `27.5%`、均长 `749 tok`）**。

2. **第二棒：双模思考对话终端 & 25 题固定统一考卷（[tools/chat.py](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/tools/chat.py) & [tests/test_chat.py](file:///c:/Users/DELL/Desktop/LLM/Thymi-2/tests/test_chat.py)，`f31e37d`）**
   - 与 `SFTDataset` 100% 逐 token 对齐（历史助手轮次折叠为空 `<think>\n\n</think>\n` 省窗口，超 2048 窗自动从最早问答平滑裁剪），兼容纯权重 `.pth` 与含 `model_cfg` / `_orig_mod.` 真断点 `.pt`；
   - 支持交互式指令（`/think`、`/fast`、`/budget N` 硬刹车、`/temp`、`/system`、`/clear`、`/status`）、中文 UTF-8 累积解码零乱码逐字流式推理、纯预训练底座续写模式（`--base`）；
   - 内置 **25 题 8 维毕业统一考卷（`--eval-suite`）**（自我认知、诚实防幻觉、格式字数约束、中小学算术/应用题、逻辑陷阱、摘要写作科普、入门编程、多轮记忆指代），自动输出 `.json` 档案与折叠思考区 `.md` 成绩单，并验证流式与 `ThymiModel.generate()` 贪心逐词 100% 一致。

- **明日计划**：验收凌晨出炉的满血 **10B 预训练底座** → 用 `download_sft.py` 打包 10 万条现代双模 SFT 精粮并在 Colab 开跑 SFT → 用 `chat.py --eval-suite` 对比 Base vs SFT 成绩单 → 开启后训练第三棒 **`train_simpo.py`** 与第四棒 **`train_grpo.py`**！



