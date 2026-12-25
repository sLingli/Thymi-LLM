import copy
import math
import torch
import torch.nn.functional as F
from config.thymi_config import ModelConfig, TrainConfig, estimate_parameters
from model.thymi import ThymiModel


def test_full_param_count():
    # 1. 真机 120M 参数量精准对账（只建模型不前向，CPU 不到 1 秒）
    cfg = ModelConfig()
    model = ThymiModel(cfg)
    assert model.lm_head.weight is model.tok_embeddings.weight, "权重共享没绑上！"
    actual = model.count_parameters()
    expected = 120_937_984
    assert actual == expected, f"参数量对不上: {actual:,} != {expected:,}"
    assert estimate_parameters(cfg) == actual

    # 覆盖全部架构开关组合，确保 estimate_parameters 与 count_parameters 永远精确一致
    for kwargs in [
        dict(use_qk_norm=False),
        dict(attention_bias=True),
        dict(tie_word_embeddings=False),
        dict(zero_centered_norm=False, use_qk_norm=False, attention_bias=True, tie_word_embeddings=False),
    ]:
        c = ModelConfig(dim=128, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=256, max_seq_len=32, **kwargs)
        m = ThymiModel(c)
        assert estimate_parameters(c) == m.count_parameters(), f"公式与模型参数量不匹配: {kwargs}"
        if not c.zero_centered_norm:
            assert torch.allclose(m.norm.weight, torch.ones_like(m.norm.weight)), "非零中心 norm 初始化被覆盖了！"

    # 配置校验拦截测试
    for bad_cfg in [
        dict(n_layers=0),
        dict(dim=0),
        dict(max_seq_len=0),
        dict(partial_rotary_factor=0.0),
        dict(partial_rotary_factor=1.5),
        dict(dim=120, n_heads=12, n_kv_heads=4, vocab_size=64, partial_rotary_factor=0.5),  # rotary_dim=5 奇数
    ]:
        try:
            ModelConfig(**bad_cfg)
            raise AssertionError(f"ModelConfig 未拦截非法参数: {bad_cfg}")
        except AssertionError as e:
            if "未拦截" in str(e):
                raise

    try:
        TrainConfig(warmup_ratio=0.6, decay_ratio=0.5)
        raise AssertionError("TrainConfig 未拦截 warmup_ratio + decay_ratio > 1.0")
    except AssertionError as e:
        if "未拦截" in str(e):
            raise

    print(f"✅ 1. Thymi-2 精确参数量: {actual:,} ({actual / 1e6:.2f}M) 及全部配置开关/校验通过")


def test_model_all():
    torch.manual_seed(0)
    # 注意 vocab_size 要是 64 的倍数
    cfg = ModelConfig(
        dim=128, n_layers=4, n_heads=4, n_kv_heads=2,
        vocab_size=512, max_seq_len=64, checkpoint_stride=2,
    )
    model = ThymiModel(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (2, 10))
    targets = torch.randint(0, cfg.vocab_size, (2, 10))
    loss_mask = torch.ones(2, 10)
    loss_mask[:, -2:] = 0  # 假装最后 2 个是 padding

    # 2. 亲眼验证刚讲完的“初始化”：第 0 步初始 Loss 应该贴着 ln(512) ≈ 6.24
    model.eval()
    _, init_loss, _ = model(tokens, targets=targets)
    expected_loss = math.log(cfg.vocab_size)
    assert abs(init_loss.item() - expected_loss) < 0.3, (
        f"初始 Loss 异常: {init_loss.item():.4f} vs ln(V)={expected_loss:.4f}"
    )
    print(f"✅ 2. 第 0 步初始 Loss = {init_loss.item():.4f}（理论瞎猜基准 ln(512) = {expected_loss:.4f}）")

    # 3. 验“分块省显存 CE”和“全量 CE”数学完全等价（故意用除不尽的 chunk_size=7 测尾巴）
    logits, _, _ = model(tokens)
    ref_ce = F.cross_entropy(logits.view(-1, cfg.vocab_size).float(), targets.reshape(-1), reduction="none")
    ref_loss = (ref_ce * loss_mask.reshape(-1)).sum() / loss_mask.sum()

    h = model.tok_embeddings(tokens)
    pos_emb = (model.cos[:10], model.sin[:10])
    for layer in model.layers:
        h, _ = layer(h, pos_emb)
    h = model.norm(h)
    chunk_loss = model._chunked_cross_entropy(h, targets, loss_mask=loss_mask, chunk_size=7)
    assert torch.allclose(chunk_loss, ref_loss, atol=1e-5), (
        f"分块 Loss 不一致: {chunk_loss.item()} vs {ref_loss.item()}"
    )
    print(f"✅ 3. 分块交叉熵（chunk=7）与全量 CE 精准一致 (loss={chunk_loss.item():.4f})")

    # 4. 整机 KV Cache 等价性（Prefill 前 6 词 + Decode 后 4 词逐字吐）
    logits_pre, _, past_kvs = model(tokens[:, :6], use_cache=True)
    outs = [logits_pre]
    for t in range(6, 10):
        lt, _, past_kvs = model(tokens[:, t : t + 1], past_kvs=past_kvs, use_cache=True)
        outs.append(lt)
    logits_cached = torch.cat(outs, dim=1)
    assert torch.allclose(logits, logits_cached, atol=1e-4), (
        f"整机 KV Cache 不一致！最大误差={(logits - logits_cached).abs().max().item()}"
    )
    print("✅ 4. 整机 4 层 Prefill + Decode KV Cache 完全一致")

    # 5. 选择性梯度检查点 (checkpoint_stride=2) + 分块 CE 训练反向传播体检（含数值梯度等价性）
    model_ref = copy.deepcopy(model)
    model_ref.config.checkpoint_stride = 0

    model.train()
    model.zero_grad()
    _, train_loss, _ = model(tokens, targets=targets, loss_mask=loss_mask)
    train_loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"{name} 没有梯度！"
        assert torch.isfinite(p.grad).all(), f"{name} 梯度出现 NaN/Inf"

    model_ref.train()
    model_ref.zero_grad()
    logits_ref, _, _ = model_ref(tokens)
    ce_ref = F.cross_entropy(logits_ref.reshape(-1, cfg.vocab_size).float(), targets.reshape(-1), reduction="none")
    loss_ref = (ce_ref * loss_mask.reshape(-1)).sum() / loss_mask.sum().clamp(min=1.0)
    loss_ref.backward()
    max_gdiff = max((p1.grad - p2.grad).abs().max().item() for p1, p2 in zip(model.parameters(), model_ref.parameters()))
    assert max_gdiff < 1e-5, f"checkpoint + 分块 CE 梯度与全量 CE 不一致: max_diff={max_gdiff}"

    # 5b. 全 0 loss_mask 与 loss_mask=None + ignore_index=-100 分母校验
    model.zero_grad()
    _, zero_loss, _ = model(tokens, targets=targets, loss_mask=torch.zeros_like(loss_mask))
    assert zero_loss.item() == 0.0 and torch.isfinite(zero_loss)
    zero_loss.backward()
    assert all(p.grad is not None and (p.grad == 0).all().item() for p in model.parameters())

    model.eval()
    targets_ign = targets.clone()
    targets_ign[:, -4:] = -100
    _, ign_loss, _ = model(tokens, targets=targets_ign, loss_mask=None)
    true_ign_loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size).float(), targets_ign.reshape(-1), ignore_index=-100)
    assert torch.allclose(ign_loss, true_ign_loss, atol=1e-5), f"-100 分母失真: {ign_loss} vs {true_ign_loss}"

    # 5c. RoPE 越界硬拦截（含 start_pos == max_seq_len - 1 且 T > 1 防静默广播）+ 空序列拦截
    _, _, kv_near_full = model(torch.randint(0, cfg.vocab_size, (1, cfg.max_seq_len - 1)), use_cache=True)
    for call_args in [
        (torch.randint(0, cfg.vocab_size, (1, cfg.max_seq_len + 1)), None),
        (torch.randint(0, cfg.vocab_size, (1, 4)), kv_near_full),
        (torch.empty((1, 0), dtype=torch.long), None),
    ]:
        try:
            model(call_args[0], past_kvs=call_args[1], use_cache=(call_args[1] is not None))
            raise AssertionError("未拦截非法序列长度 / RoPE 越界")
        except ValueError:
            pass

    # 5d. 纯 bf16 模型转换下，RoPE cos/sin buffer 保持 fp32 精度不退化
    m_bf16 = ThymiModel(cfg).eval().to(torch.bfloat16)
    assert m_bf16.cos.dtype == torch.float32 and m_bf16.sin.dtype == torch.float32
    assert "cos" not in m_bf16.state_dict() and "sin" not in m_bf16.state_dict()
    assert ((m_bf16.cos**2 + m_bf16.sin**2) - 1.0).abs().max().item() < 1e-5
    out_bf16, _, _ = m_bf16(tokens)
    assert out_bf16.dtype == torch.bfloat16 and torch.isfinite(out_bf16).all()

    # 5e. torch.compile 固定 shape 0 图打断 + 动态 T 下 fullgraph=True 验证无 SymBool 图打断
    model.train()
    exp_fixed = torch._dynamo.explain(model)(tokens, targets=targets, loss_mask=loss_mask)
    assert exp_fixed.graph_break_count == 0, f"固定 shape 出现图打断: {exp_fixed.break_reasons}"
    torch._dynamo.reset()
    cm_dyn = torch.compile(model, backend="eager", dynamic=True, fullgraph=True)
    for t_len in (8, 12, 16):
        lg, _, _ = cm_dyn(torch.randint(0, cfg.vocab_size, (2, t_len)))
        assert lg.shape == (2, t_len, cfg.vocab_size)
    torch._dynamo.reset()

    print("✅ 5. checkpoint + 分块 CE 梯度等价、-100/全0 mask、RoPE 越界与 bf16 保真、torch.compile 全部通过")

def test_generate():
    torch.manual_seed(0)
    cfg = ModelConfig(
        dim=128, n_layers=4, n_heads=4, n_kv_heads=2,
        vocab_size=512, max_seq_len=32,
    )
    model = ThymiModel(cfg).eval()
    prompt = torch.randint(0, cfg.vocab_size, (1, 5))

    out_cached = model.generate(prompt, max_new_tokens=6, temperature=0.0)
    seq_naive = prompt.clone()
    for _ in range(6):
        logits, _, _ = model(seq_naive, use_cache=False)
        nxt = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        seq_naive = torch.cat([seq_naive, nxt], dim=1)
    assert torch.equal(out_cached, seq_naive), f"KV Cache 生成结果不一致: {out_cached} vs {seq_naive}"
    print("✅ 6. generate() KV Cache 贪心生成与无 Cache 全文重算逐字一致")

    out_sample = model.generate(
        prompt, max_new_tokens=6, temperature=0.8, top_k=20, top_p=0.9, repetition_penalty=1.2
    )
    assert out_sample.shape == (1, 11)
    print("✅ 7. generate() Top-k + Top-p + 重复惩罚采样跑通")

    think_end_id = 500
    out_think = model.generate(
        prompt, max_new_tokens=8, temperature=0.0,
        think_end_id=think_end_id, max_think_tokens=4,
    )
    new_toks = out_think[0, 5:].tolist()
    assert think_end_id in new_toks[:4], f"思考预算没刹住车！新生成的词: {new_toks}"
    print(f"✅ 8. 思考预算硬刹车生效！前 4 个新词内强行闭合 </think>({think_end_id}): {new_toks}")

    fake_eos = int(out_cached[0, 5].item())
    out_eos = model.generate(prompt, max_new_tokens=10, temperature=0.0, eos_token_id=fake_eos)
    assert out_eos.shape == (1, 6), f"没有在 EOS 提前停机！实际长度={out_eos.shape[1]}"
    print(f"✅ 9. EOS({fake_eos}) 提前停机生效！请求 10 词，吐出 1 词立刻收工！")

    # 10. batch > 1 早停冻结 + 已结束样本绝不强插 </think>
    cfg_u = ModelConfig(
        dim=64, n_layers=2, n_heads=4, n_kv_heads=2,
        vocab_size=128, max_seq_len=32, tie_word_embeddings=False, dropout=0.3,
    )
    mu = ThymiModel(cfg_u).eval()
    p0 = torch.tensor([[1, 2, 3, 4]])
    p1 = torch.tensor([[10, 20, 30, 40]])
    eos0 = int(mu(p0)[0][0, -1].argmax().item())
    think_id = (eos0 + 1) % cfg_u.vocab_size
    out_b = mu.generate(
        torch.cat([p0, p1], dim=0), max_new_tokens=6, temperature=0.0,
        eos_token_id=eos0, think_end_id=think_id, max_think_tokens=4,
    )
    gen_len = out_b.size(1) - 4
    assert gen_len >= 4, f"批生成提前结束，未能覆盖思考闭合步: gen_len={gen_len}"
    assert out_b[0, 4:].tolist() == [eos0] * gen_len, f"已完成样本未冻结或被插 </think>: {out_b[0, 4:].tolist()}"
    assert think_id in out_b[1, 4:8].tolist(), f"未完成样本未触发思考闭合: {out_b[1, 4:].tolist()}"

    # 11. 极端参数、空输入、极小温度与 train() 态自动切 eval() + 恢复
    out_tk0 = mu.generate(p0, max_new_tokens=3, temperature=1.0, top_k=0)
    assert out_tk0.shape == (1, 7)
    out_tiny_t = mu.generate(p0, max_new_tokens=3, temperature=1e-40)
    assert out_tiny_t.shape == (1, 7)

    mu.train()
    torch.manual_seed(1)
    g1 = mu.generate(p0, max_new_tokens=5, temperature=0.0)
    assert mu.training, "generate() 后未恢复原 train() 状态！"
    torch.manual_seed(2)
    g2 = mu.generate(p0, max_new_tokens=5, temperature=0.0)
    assert torch.equal(g1, g2), "train() 态调用 generate() 时 dropout 未关闭！"

    for bad_kwargs in [
        dict(idx=torch.empty((1, 0), dtype=torch.long), max_new_tokens=2),
        dict(idx=p0, max_new_tokens=-1),
        dict(idx=p0, max_new_tokens=2, top_k=-1),
        dict(idx=p0, max_new_tokens=2, repetition_penalty=0.0),
        dict(idx=p0, max_new_tokens=2, repetition_penalty=-1.5),
        dict(idx=p0, max_new_tokens=2, think_end_id=99, max_think_tokens=0),
    ]:
        try:
            mu.generate(**bad_kwargs)
            raise AssertionError(f"generate() 未拦截非法参数: {bad_kwargs}")
        except ValueError:
            pass
    assert mu.training, "generate() 异常路径后未保持原 train() 状态！"
    print("✅ 10-11. generate() 批推理早停冻结、极端采样边界与 train/eval 状态保护全部通过")


if __name__ == "__main__":
    test_full_param_count()
    test_model_all()
    test_generate()