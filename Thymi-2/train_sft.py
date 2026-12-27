import argparse
from dataclasses import asdict
from datetime import datetime
from functools import partial
import gc
import json
import math
import os
import sys
import time

import torch
from torch.utils.data import DataLoader, Subset
from tokenizers import Tokenizer
from tqdm import tqdm

from config.thymi_config import ModelConfig, TrainConfig
from data.dataset import SFTDataset, sft_collate_fn
from model.thymi import ThymiModel
from optim import build_optimizer, get_lr, patch_optimizer_fused, set_lr
from tools.train_utils import (
    ResumableLengthBucketSampler,
    ResumableRandomSampler,
    Tee,
    atomic_save,
    fmt_duration,
    has_nonfinite_params,
    sanitize_json,
    setup_cuda_perf,
    sync_log_file,
    unwrap_model,
)


@torch.no_grad()
def evaluate_sft(model, val_loader, device: str, amp_dtype, use_amp: bool) -> tuple[float, float]:
    """按有效助手回答 Token 数加权评估 SFT 验证集（绝不被 padding 或用户输入稀释）"""
    t0 = time.perf_counter()
    model.eval()
    total_loss = 0.0
    total_ans_tokens = 0.0
    for X, Y, loss_mask in val_loader:
        ans_toks = float(loss_mask.sum().item())
        if ans_toks <= 0:
            continue
        X = X.to(device, non_blocking=True)
        Y = Y.to(device, non_blocking=True)
        loss_mask = loss_mask.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            _, loss, _ = model(X, targets=Y, loss_mask=loss_mask)
        total_loss += loss.item() * ans_toks
        total_ans_tokens += ans_toks
    model.train()
    avg_loss = (total_loss / total_ans_tokens) if total_ans_tokens > 0 else float("inf")
    return avg_loss, time.perf_counter() - t0


def parse_args():
    mcfg = ModelConfig()
    parser = argparse.ArgumentParser(description="Thymi-2 双模思考多轮 SFT 微调引擎")
    parser.add_argument("--ckpt", type=str, required=True, help="预训练底座纯权重路径（如 ckpt/pretrain_best.pth）")
    parser.add_argument("--data", type=str, default="data/processed/sft.jsonl")
    parser.add_argument("--val-data", type=str, default="data/processed/sft_val.jsonl")
    parser.add_argument("--tokenizer", type=str, default="tokenizer/tokenizer.json")
    parser.add_argument("--out-dir", type=str, default="ckpt")
    parser.add_argument("--log-dir", type=str, default="logs")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accum-steps", type=int, default=8, help="等效 batch = 8×8 = 64")
    parser.add_argument("--seq-len", type=int, default=mcfg.max_seq_len)
    parser.add_argument("--lr", type=float, default=2e-5, help="SFT 小步微调，防遗忘底座能力")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--checkpoint-stride", type=int, default=mcfg.checkpoint_stride)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--save-interval", type=int, default=200)
    parser.add_argument("--no-think-template", action="store_true", help="关闭快答空 <think> 模板")
    parser.add_argument("--no-length-bucket", action="store_true", help="关闭长度分桶（退回随机混批，消融对比用）")
    parser.add_argument("--compile", action="store_true", help="开启 torch.compile（变长 SFT 默认关闭以避免动态长度反复重编译）")
    parser.add_argument("--no-compile", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    return parser.parse_args()

def run_sft(
    model_cfg: ModelConfig,
    cfg: TrainConfig,
    ckpt_path: str,
    tokenizer_path: str = "tokenizer/tokenizer.json",
    log_dir: str = "logs",
    use_think_template: bool = True,
    group_by_length: bool = True,
    max_steps: int = 0,
    no_save: bool = False,
) -> dict:
    setup_cuda_perf()
    torch.manual_seed(cfg.seed)

    device = cfg.device if torch.cuda.is_available() else "cpu"
    use_cuda = str(device).startswith("cuda")
    dev_idx = None
    if use_cuda:
        dev_obj = torch.device(device)
        dev_idx = dev_obj.index if dev_obj.index is not None else torch.cuda.current_device()
        if cfg.dtype == "float16":
            raise ValueError("train_sft.py 暂未启用 GradScaler，不支持 float16 训练，请改用 bfloat16 或 float32。")
        if cfg.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise ValueError(
                f"当前 GPU ({torch.cuda.get_device_name(dev_idx)}) 不支持原生 bfloat16，请切换 A100/L4 或改用 float32。"
            )
    use_amp = use_cuda and (cfg.dtype == "bfloat16")
    amp_dtype = torch.bfloat16

    os.makedirs(log_dir, exist_ok=True)
    log_mode = "a" if cfg.resume else "w"
    log_path = os.path.join(log_dir, "train_sft.log")
    metrics_path = os.path.join(log_dir, "sft_metrics.jsonl")
    orig_stdout = sys.stdout
    tee_stdout = None
    _log_file = None
    _metrics_file = None

    def log_metric(record: dict) -> None:
        record["ts"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if _metrics_file is not None:
            try:
                _metrics_file.write(json.dumps(sanitize_json(record), ensure_ascii=False, allow_nan=False) + "\n")
            except (OSError, ValueError):
                pass

    def sync_logs() -> None:
        nonlocal _log_file, _metrics_file
        _log_file = sync_log_file(_log_file, log_path)
        if tee_stdout is not None and len(tee_stdout.streams) > 1:
            tee_stdout.streams[1] = _log_file
        _metrics_file = sync_log_file(_metrics_file, metrics_path)

    try:
        _log_file = open(log_path, log_mode, encoding="utf-8", buffering=1)
        _metrics_file = open(metrics_path, log_mode, encoding="utf-8", buffering=1)
        tee_stdout = Tee(orig_stdout, _log_file)
        sys.stdout = tee_stdout

        # 1. 造原始模型 + Fused AdamW (1D/2D 分组)
        raw_model = ThymiModel(model_cfg).to(device)
        optimizer = build_optimizer(raw_model, cfg, device=device)

        # 2. 加载分词器 + 多轮双模思考数据集
        tokenizer = Tokenizer.from_file(tokenizer_path)
        pad_id = tokenizer.token_to_id("<pad>")
        pad_id = 0 if pad_id is None else pad_id
        collate = partial(sft_collate_fn, pad_id=pad_id, pad_to_multiple=64, max_seq_len=cfg.max_seq_len)

        dataset = SFTDataset(cfg.data_path, tokenizer, max_length=cfg.max_seq_len, use_think_template=use_think_template)
        assert len(dataset) > 0, "SFT 训练集为空！"
        val_loader = None
        if cfg.val_path and os.path.exists(cfg.val_path):
            val_ds = SFTDataset(cfg.val_path, tokenizer, max_length=cfg.max_seq_len, use_think_template=use_think_template)
            if len(val_ds) > 0:
                # 验证集按长度排序提速 ~2.5×（加权平均与顺序无关，数学 100% 等价）
                val_order = sorted(range(len(val_ds)), key=val_ds.byte_lengths.__getitem__)
                val_loader = DataLoader(
                    Subset(val_ds, val_order), batch_size=cfg.batch_size, shuffle=False,
                    num_workers=min(2, cfg.num_workers) if use_cuda else 0,
                    pin_memory=use_cuda, collate_fn=collate,
                )

        # 3. 算全量总步数（--max-steps 仅作早停上限，不改写总步数以保证分段续训 LR 连续！）
        eff_batch = cfg.batch_size * cfg.accumulation_steps
        assert len(dataset) >= eff_batch, (
            f"SFT 训练集样本数 ({len(dataset)}) 小于单步等效批大小 "
            f"batch_size×accumulation_steps ({cfg.batch_size}×{cfg.accumulation_steps}={eff_batch})，无法完成 1 个优化步！"
        )
        micro_per_epoch = len(dataset) // cfg.batch_size
        steps_per_epoch = micro_per_epoch // cfg.accumulation_steps
        total_steps = steps_per_epoch * cfg.epochs

        # 4. 加载权重（优先 SFT 真断点 > 预训练底座，严格校验 key）
        last_ckpt_path = os.path.join(cfg.out_dir, "sft_last.pt")
        best_ckpt_path = os.path.join(cfg.out_dir, "sft_best.pth")
        final_ckpt_path = os.path.join(cfg.out_dir, "sft_final.pth")

        start_epoch, global_step, start_sample_idx = 1, 0, 0
        best_val_loss, prior_elapsed_s = float("inf"), 0.0

        if cfg.resume and os.path.exists(last_ckpt_path):
            print(f"  [SFT 续训] 加载真断点：{last_ckpt_path}")
            ckpt = torch.load(last_ckpt_path, map_location="cpu", weights_only=True)
            raw_model.load_state_dict(ckpt["model"], strict=True)
            patch_optimizer_fused(ckpt["optimizer"], use_cuda)
            optimizer.load_state_dict(ckpt["optimizer"])
            start_epoch = int(ckpt.get("epoch", 1))
            global_step = int(ckpt.get("step", 0))
            start_sample_idx = int(ckpt.get("samples_consumed", 0))
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            prior_elapsed_s = float(ckpt.get("elapsed_seconds", 0.0))
            del ckpt
        else:
            print(f"  [SFT 开局] 加载预训练底座：{ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            raw_model.load_state_dict(state, strict=True)
            del ckpt
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

        use_compile = cfg.use_compile and use_cuda
        model = torch.compile(raw_model) if use_compile else raw_model

        print("=" * 72)
        print(f"  Thymi-2 双模思考 SFT | device={device} | lr={cfg.learning_rate} | think_tpl={use_think_template}")
        print(f"  样本={len(dataset):,} | 总步数={total_steps:,} | 续训步={global_step:,} | bucket={group_by_length} | compile={use_compile}")
        print("=" * 72)
        log_metric({
            "event": "sft_start", "params": raw_model.count_parameters(),
            "samples": len(dataset), "total_steps": total_steps, "resume_step": global_step,
            "lr": cfg.learning_rate, "use_think_template": use_think_template,
            "group_by_length": group_by_length,
        })

        session_t0 = time.perf_counter()
        last_saved_step = global_step
        last_eval_step = -1

        def total_elapsed_s() -> float:
            return prior_elapsed_s + (time.perf_counter() - session_t0)

        def save_sft_checkpoint(cur_epoch: int, cur_samples: int, tag: str = "定时"):
            nonlocal last_saved_step
            if no_save:
                return
            unwrapped = unwrap_model(model)
            if has_nonfinite_params(unwrapped):
                print(f"  [熔断警告] 检测到模型参数含 NaN/Inf，拒绝写入 SFT {tag}断点！", flush=True)
                return
            t_sv = time.perf_counter()
            payload = {
                "model": unwrapped.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": cur_epoch, "step": global_step,
                "samples_consumed": cur_samples, "best_val_loss": best_val_loss,
                "elapsed_seconds": total_elapsed_s(),
                "seed": cfg.seed,
                "use_think_template": use_think_template,
                "model_cfg": asdict(model_cfg),
            }
            atomic_save(payload, last_ckpt_path, backup=True)
            save_s = time.perf_counter() - t_sv
            last_saved_step = global_step
            print(f"  [{tag}断点已保存] step={global_step:,}, samples={cur_samples:,}, 耗时={save_s:.1f}s", flush=True)
            log_metric({
                "event": "sft_checkpoint", "tag": tag, "step": global_step,
                "samples_consumed": cur_samples, "elapsed_s": round(total_elapsed_s(), 1),
                "save_s": round(save_s, 2),
            })
            sync_logs()

        # 开局考一次 SFT 验证集（用 unwrap_model 防动态长度重编译）
        if val_loader is not None and global_step == 0:
            v_loss, v_s = evaluate_sft(unwrap_model(model), val_loader, device, amp_dtype, use_amp)
            v_ppl = math.exp(min(20.0, v_loss))
            print(f"  [SFT 开局验证] step 0  val_loss={v_loss:.4f}  val_ppl={v_ppl:.2f}  ({v_s:.1f}s)", flush=True)
            log_metric({
                "event": "sft_eval", "step": 0, "val_loss": round(v_loss, 5),
                "val_ppl": round(v_ppl, 2), "val_s": round(v_s, 2),
                "elapsed_s": round(total_elapsed_s(), 1),
            })
            sync_logs()

        model.train()
        stop_early = False
        aborted_nan = False
        consec_nan_steps = 0
        MAX_CONSEC_NAN = 10
        cur_epoch = start_epoch
        committed_samples = start_sample_idx

        try:
            for epoch in range(start_epoch, cfg.epochs + 1):
                if global_step >= total_steps or (max_steps > 0 and global_step >= max_steps):
                    break
                cur_epoch = epoch
                epoch_start_idx = start_sample_idx if epoch == start_epoch else 0
                committed_samples = epoch_start_idx

                if group_by_length:
                    sampler = ResumableLengthBucketSampler(
                        dataset.byte_lengths, batch_size=cfg.batch_size,
                        seed=cfg.seed + epoch, start_index=epoch_start_idx,
                    )
                else:
                    sampler = ResumableRandomSampler(len(dataset), seed=cfg.seed + epoch, start_index=epoch_start_idx)
                dataloader = DataLoader(
                    dataset, batch_size=cfg.batch_size, sampler=sampler,
                    num_workers=cfg.num_workers if use_cuda else 0,
                    pin_memory=use_cuda, collate_fn=collate, drop_last=True,
                )

                pbar = tqdm(dataloader, desc=f"SFT Epoch {epoch}", file=sys.stderr)
                optimizer.zero_grad(set_to_none=True)

                w_steps, w_loss, w_gnorm, w_ans_toks, w_pad_toks, w_total_toks = 0, 0.0, 0.0, 0, 0, 0
                s_loss_sum = torch.zeros((), device=device)
                s_ans_toks, s_samples, micro_count = 0, 0, 0
                t_window = time.perf_counter()

                for X, Y, loss_mask in pbar:
                    batch_n = X.size(0)
                    ans_toks = int(loss_mask.sum().item())
                    w_pad_toks += int((X == pad_id).sum().item())
                    w_total_toks += X.numel()
                    s_samples += batch_n
                    micro_count += 1

                    # 跳过全 0 loss_mask 微批（防空跑反传并防止稀释梯度/训练 loss）
                    if ans_toks > 0:
                        X = X.to(device, non_blocking=True)
                        Y = Y.to(device, non_blocking=True)
                        loss_mask = loss_mask.to(device, non_blocking=True)

                        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                            _, loss, _ = model(X, targets=Y, loss_mask=loss_mask)

                        # 按有效回答 Token 数累加总损失并反传，整步按 s_ans_toks 归一化（0 额外显存）
                        s_loss_sum = s_loss_sum + loss.detach() * float(ans_toks)
                        s_ans_toks += ans_toks
                        (loss * float(ans_toks)).backward()

                    if micro_count == cfg.accumulation_steps:
                        if s_ans_toks <= 0:
                            optimizer.zero_grad(set_to_none=True)
                            committed_samples += s_samples
                            s_loss_sum.zero_()
                            s_ans_toks, s_samples, micro_count = 0, 0, 0
                            continue

                        inv_toks = 1.0 / float(s_ans_toks)
                        for p in raw_model.parameters():
                            if p.grad is not None:
                                p.grad.mul_(inv_toks)

                        gnorm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip))
                        loss_finite = bool(torch.isfinite(s_loss_sum).item())
                        step_loss = float(s_loss_sum.item()) * inv_toks if loss_finite else float("nan")
                        if (not loss_finite) or (not math.isfinite(gnorm)):
                            optimizer.zero_grad(set_to_none=True)
                            committed_samples += s_samples
                            consec_nan_steps += 1
                            s_loss_sum.zero_()
                            s_ans_toks, s_samples, micro_count = 0, 0, 0
                            print(
                                f"  [SFT NaN/Inf 熔断跳过] step={global_step} loss={step_loss} gnorm={gnorm} "
                                f"(连续 {consec_nan_steps}/{MAX_CONSEC_NAN})",
                                flush=True,
                            )
                            log_metric({
                                "event": "nan_skip", "epoch": epoch, "step": global_step,
                                "loss": step_loss, "grad_norm": gnorm,
                                "consec_nan_steps": consec_nan_steps,
                                "elapsed_s": round(total_elapsed_s(), 1),
                            })
                            if consec_nan_steps >= MAX_CONSEC_NAN:
                                print(
                                    f"  [SFT NaN/Inf 连续 {MAX_CONSEC_NAN} 步熔断] 安全中止训练且禁止保存污染权重！",
                                    flush=True,
                                )
                                aborted_nan = True
                                stop_early = True
                                break
                            continue

                        consec_nan_steps = 0
                        lr = get_lr(
                            global_step, total_steps, cfg.learning_rate,
                            cfg.warmup_ratio, cfg.decay_ratio, scheduler=cfg.scheduler,
                        )
                        set_lr(optimizer, lr)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

                        global_step += 1
                        committed_samples += s_samples
                        w_steps += 1
                        w_loss += step_loss
                        w_gnorm += gnorm
                        w_ans_toks += s_ans_toks
                        s_loss_sum.zero_()
                        s_ans_toks, s_samples, micro_count = 0, 0, 0

                        if (cfg.log_interval > 0 and global_step % cfg.log_interval == 0) or global_step == 1:
                            dt = max(1e-4, time.perf_counter() - t_window)
                            avg_loss = w_loss / max(1, w_steps)
                            ppl = math.exp(min(20.0, avg_loss))
                            ans_tps = w_ans_toks / dt
                            pad_pct = (w_pad_toks / max(1, w_total_toks)) * 100.0
                            vram_peak = torch.cuda.max_memory_allocated(dev_idx) / (1024 ** 3) if use_cuda else 0.0
                            vram_str = f" | vram_peak={vram_peak:.1f}G" if use_cuda else ""
                            elapsed_now = total_elapsed_s()
                            print(
                                f"step {global_step:>5}/{total_steps} | loss={avg_loss:.4f} ppl={ppl:>6.2f} | "
                                f"lr={lr:.2e} gnorm={w_gnorm/w_steps:.2f} | ans_tok/s={ans_tps/1e3:.1f}k pad={pad_pct:>4.1f}%{vram_str} | {fmt_duration(elapsed_now)}",
                                flush=True,
                            )
                            log_metric({
                                "event": "sft", "epoch": epoch, "step": global_step,
                                "loss": round(avg_loss, 5), "ppl": round(ppl, 2), "lr": lr,
                                "grad_norm": round(w_gnorm / w_steps, 4),
                                "ans_tok_per_s": round(ans_tps, 1),
                                "pad_waste_pct": round(pad_pct, 2),
                                "vram_peak_gb": round(vram_peak, 3),
                                "elapsed_s": round(elapsed_now, 1),
                            })
                            w_steps, w_loss, w_gnorm, w_ans_toks, w_pad_toks, w_total_toks = 0, 0.0, 0.0, 0, 0, 0
                            t_window = time.perf_counter()

                        t_pause = time.perf_counter()
                        did_pause = False
                        if val_loader is not None and cfg.eval_interval > 0 and global_step % cfg.eval_interval == 0:
                            v_loss, v_s = evaluate_sft(unwrap_model(model), val_loader, device, amp_dtype, use_amp)
                            v_ppl = math.exp(min(20.0, v_loss))
                            improved = math.isfinite(v_loss) and (v_loss < best_val_loss)
                            print(f"  [SFT 验证] step {global_step:>5}  val_loss={v_loss:.4f}  val_ppl={v_ppl:.2f}  ({v_s:.1f}s){' ★ 新低!' if improved else ''}", flush=True)
                            log_metric({
                                "event": "sft_eval", "step": global_step, "val_loss": round(v_loss, 5),
                                "val_ppl": round(v_ppl, 2), "is_best": improved, "val_s": round(v_s, 2),
                                "elapsed_s": round(total_elapsed_s(), 1),
                            })
                            if improved:
                                best_val_loss = v_loss
                                if not no_save and not has_nonfinite_params(unwrap_model(model)):
                                    atomic_save(unwrap_model(model).state_dict(), best_ckpt_path)
                            sync_logs()
                            last_eval_step = global_step
                            did_pause = True

                        if cfg.save_interval > 0 and global_step % cfg.save_interval == 0:
                            save_sft_checkpoint(epoch, committed_samples, tag="定时")
                            did_pause = True

                        if did_pause:
                            t_window += time.perf_counter() - t_pause

                        if max_steps > 0 and global_step >= max_steps:
                            stop_early = True
                            break

                start_sample_idx = 0
                if stop_early:
                    break
        except KeyboardInterrupt:
            if global_step != last_saved_step and not aborted_nan:
                print("\n  [捕获 Ctrl+C] 正在紧急保存 SFT 断点...")
                save_sft_checkpoint(cur_epoch, committed_samples, tag="紧急")
            else:
                print("\n  [捕获 Ctrl+C] 当前 SFT 断点已是最新，跳过重复保存。")
            return {"step": global_step, "best_val_loss": best_val_loss, "final_val_loss": None}

        if aborted_nan:
            return {
                "step": global_step,
                "best_val_loss": best_val_loss,
                "final_val_loss": None,
                "aborted_nan": True,
            }

        final_val = None
        if val_loader is not None and global_step != last_eval_step:
            final_val, v_s = evaluate_sft(unwrap_model(model), val_loader, device, amp_dtype, use_amp)
            final_ppl = math.exp(min(20.0, final_val))
            print(f"\n  [SFT 最终验证] step {global_step:,}  val_loss={final_val:.4f}  val_ppl={final_ppl:.2f}  ({v_s:.1f}s)")
            log_metric({
                "event": "sft_eval_final", "step": global_step, "val_loss": round(final_val, 5),
                "val_ppl": round(final_ppl, 2), "val_s": round(v_s, 2),
                "elapsed_s": round(total_elapsed_s(), 1),
            })
            if math.isfinite(final_val) and final_val < best_val_loss:
                best_val_loss = final_val
                if not no_save and not has_nonfinite_params(unwrap_model(model)):
                    atomic_save(unwrap_model(model).state_dict(), best_ckpt_path)

        if not no_save and not has_nonfinite_params(unwrap_model(model)):
            if global_step != last_saved_step:
                save_sft_checkpoint(cur_epoch, committed_samples, tag="收尾")
            atomic_save(unwrap_model(model).state_dict(), final_ckpt_path)

        return {"step": global_step, "best_val_loss": best_val_loss, "final_val_loss": final_val}
    finally:
        sys.stdout = orig_stdout
        for res in (_log_file, _metrics_file):
            if res is not None:
                try:
                    res.close()
                except Exception:
                    pass


def main():
    args = parse_args()
    mcfg = ModelConfig(max_seq_len=args.seq_len, checkpoint_stride=args.checkpoint_stride)
    cfg = TrainConfig(
        data_path=args.data, val_path=args.val_data, out_dir=args.out_dir,
        batch_size=args.batch_size, accumulation_steps=args.accum_steps, max_seq_len=args.seq_len,
        optimizer="adamw", scheduler="cosine", learning_rate=args.lr, epochs=args.epochs,
        use_compile=(args.compile and not args.no_compile), num_workers=args.num_workers,
        log_interval=args.log_interval, eval_interval=args.eval_interval,
        save_interval=args.save_interval, resume=(not args.no_resume),
    )
    run_sft(
        mcfg, cfg, ckpt_path=args.ckpt, tokenizer_path=args.tokenizer,
        log_dir=args.log_dir, use_think_template=(not args.no_think_template),
        group_by_length=(not args.no_length_bucket),
        max_steps=args.max_steps, no_save=args.no_save,
    )


if __name__ == "__main__":
    main()