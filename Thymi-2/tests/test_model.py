import math
import torch
import torch.nn.functional as F
from config.thymi_config import ModelConfig
from model.thymi import ThymiModel


def test_full_param_count():
    # 1. 真机 120M 参数量精准对账（只建模型不前向，CPU 不到 1 秒）
    cfg = ModelConfig()
    model = ThymiModel(cfg)
    assert model.lm_head.weight is model.tok_embeddings.weight, "权重共享没绑上！"
    actual = model.count_parameters()
    expected = 120_937_984
    assert actual == expected, f"参数量对不上: {actual:,} != {expected:,}"
    print(f"✅ 1. Thymi-2 精确参数量: {actual:,} ({actual / 1e6:.2f}M)")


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

    # 5. 选择性梯度检查点 (checkpoint_stride=2) + 分块 CE 训练反向传播体检
    model.train()
    _, train_loss, _ = model(tokens, targets=targets, loss_mask=loss_mask)
    train_loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"{name} 没有梯度！"
        assert torch.isfinite(p.grad).all(), f"{name} 梯度出现 NaN/Inf"
    print("✅ 5. checkpoint_stride=2 + 分块 CE 反向传播全员有梯度且无 NaN")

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
    print(f"✅ 9. EOS({fake_eos}) 提前停机生效！请求 10 词，吐出 2 词立刻收工！")


if __name__ == "__main__":
    test_full_param_count()
    test_model_all()
    test_generate()