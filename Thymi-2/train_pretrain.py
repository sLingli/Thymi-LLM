import argparse
from dataclasses import asdict
from datetime import datetime
import gc
import json
import math
import os
import sys
import time

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from config.thymi_config import ModelConfig, TrainConfig
from data.dataset import PretrainBinDataset
from model.thymi import ThymiModel
from optim import build_optimizer, get_lr, patch_optimizer_fused, set_lr
from tools.train_utils import (
    ResumableRandomSampler,
    Tee,
    atomic_save,
    compute_bpb,
    detect_gpu_peak_tflops,
    fmt_duration,
    has_nonfinite_params,
    load_bytes_per_token,
    sanitize_json,
    setup_cuda_perf,
    sync_log_file,
    unwrap_model,
)


@torch.no_grad()
def evaluate(model, val_loader, device: str, amp_dtype, use_amp: bool) -> tuple[float, float]:
    """按真实 token 数加权评估固定验证集（彻底消除换 batch_size 导致的考卷变化坑）"""
    t0 = time.perf_counter()
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for X, Y in val_loader:
        X = X.to(device, non_blocking=True)
        Y = Y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            _, loss, _ = model(X, targets=Y)
        n_toks = X.numel()
        total_loss += loss.item() * n_toks
        total_tokens += n_toks
    model.train()
    avg_loss = (total_loss / total_tokens) if total_tokens > 0 else float("inf")
    return avg_loss, time.perf_counter() - t0


def parse_args():
    cfg = TrainConfig()
    mcfg = ModelConfig()
    parser = argparse.ArgumentParser(description="Thymi-2 现代预训练引擎")
    parser.add_argument("--data", type=str, default=cfg.data_path)
    parser.add_argument("--val-data", type=str, default=cfg.val_path)
    parser.add_argument("--out-dir", type=str, default=cfg.out_dir)
    parser.add_argument("--log-dir", type=str, default="logs")
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--accum-steps", type=int, default=cfg.accumulation_steps)
    parser.add_argument("--seq-len", type=int, default=cfg.max_seq_len)
    parser.add_argument("--optimizer", type=str, default=cfg.optimizer, choices=["adamw", "muon"])
    parser.add_argument("--scheduler", type=str, default=cfg.scheduler, choices=["wsd", "cosine"])
    parser.add_argument("--lr", type=float, default=cfg.learning_rate)
    parser.add_argument("--epochs", type=int, default=cfg.epochs)
    parser.add_argument("--checkpoint-stride", type=int, default=mcfg.checkpoint_stride)
    parser.add_argument("--eval-samples", type=int, default=cfg.eval_samples)
    parser.add_argument("--num-workers", type=int, default=cfg.num_workers)
    parser.add_argument("--log-interval", type=int, default=cfg.log_interval)
    parser.add_argument("--eval-interval", type=int, default=cfg.eval_interval)
    parser.add_argument("--save-interval", type=int, default=cfg.save_interval)
    parser.add_argument("--no-compile", action="store_true", help="关闭 torch.compile（消融对比用）")
    parser.add_argument("--max-steps", type=int, default=0, help=">0 时跑满指定优化步提前收工")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    return parser.parse_args()

def run_pretrain(
    model_cfg: ModelConfig,
    cfg: TrainConfig,
    log_dir: str = "logs",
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
            raise ValueError("train_pretrain.py 暂未启用 GradScaler，不支持 float16 训练，请改用 bfloat16 或 float32。")
        if cfg.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise ValueError(
                f"当前 GPU ({torch.cuda.get_device_name(dev_idx)}) 不支持原生 bfloat16，请切换 A100/L4 或改用 float32。"
            )
    use_amp = use_cuda and (cfg.dtype == "bfloat16")
    amp_dtype = torch.bfloat16
    gpu_name = torch.cuda.get_device_name(dev_idx) if use_cuda else "CPU"
    gpu_peak_tflops = detect_gpu_peak_tflops(gpu_name) if use_cuda else 0.0
    vram_total_gb = (
        torch.cuda.get_device_properties(dev_idx).total_memory / (1024 ** 3)
        if use_cuda else 0.0
    )

    os.makedirs(log_dir, exist_ok=True)
    log_mode = "a" if cfg.resume else "w"
    log_path = os.path.join(log_dir, "train_pretrain.log")
    metrics_path = os.path.join(log_dir, "metrics.jsonl")
    orig_stdout = sys.stdout
    tee_stdout = None
    _log_file = None
    _metrics_file = None
    dataset = None
    val_dataset = None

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

        # 1. 造原始模型 + 优化器（先加载断点，最后再包 torch.compile！）
        raw_model = ThymiModel(model_cfg).to(device)
        n_params = raw_model.count_parameters()
        optimizer = build_optimizer(raw_model, cfg, device=device)

        # 2. 零拷贝加载预训练 & 固定验证集
        dataset = PretrainBinDataset(cfg.data_path, seq_len=cfg.max_seq_len)
        val_loader = None
        val_bpt = 0.0
        if cfg.val_path and os.path.exists(cfg.val_path):
            val_dataset = PretrainBinDataset(cfg.val_path, seq_len=cfg.max_seq_len)
            val_bpt = load_bytes_per_token(cfg.val_path)
            n_val = min(len(val_dataset), cfg.eval_samples) if cfg.eval_samples > 0 else len(val_dataset)
            if n_val > 0:
                val_subset = Subset(val_dataset, range(n_val))
                val_loader = DataLoader(
                    val_subset,
                    batch_size=cfg.batch_size,
                    shuffle=False,
                    num_workers=min(2, cfg.num_workers) if use_cuda else 0,
                    pin_memory=use_cuda,
                )

        # 3. 计算全量总步数（--max-steps 仅作早停上限，不改写总步数以保证分段续训 LR 连续！）
        assert len(dataset) > 0, "训练集为空（.bin 长度不足 seq_len + 1）！"
        eff_batch = cfg.batch_size * cfg.accumulation_steps
        assert len(dataset) >= eff_batch, (
            f"训练集样本块数 ({len(dataset)}) 小于单步等效批大小 "
            f"batch_size×accumulation_steps ({cfg.batch_size}×{cfg.accumulation_steps}={eff_batch})，无法完成 1 个优化步！"
        )
        micro_per_epoch = len(dataset) // cfg.batch_size
        steps_per_epoch = micro_per_epoch // cfg.accumulation_steps
        total_steps = steps_per_epoch * cfg.epochs

        # 4. 检查真断点续训
        last_ckpt_path = os.path.join(cfg.out_dir, "pretrain_last.pt")
        best_ckpt_path = os.path.join(cfg.out_dir, "pretrain_best.pth")
        final_ckpt_path = os.path.join(cfg.out_dir, "pretrain_final.pth")

        start_epoch, global_step, start_sample_idx = 1, 0, 0
        tokens_seen, best_val_loss, prior_elapsed_s = 0, float("inf"), 0.0

        if cfg.resume and os.path.exists(last_ckpt_path):
            print(f"  [续训] 从 CPU 安全加载真断点：{last_ckpt_path}")
            ckpt = torch.load(last_ckpt_path, map_location="cpu", weights_only=True)
            raw_model.load_state_dict(ckpt["model"])
            patch_optimizer_fused(ckpt["optimizer"], use_cuda)
            optimizer.load_state_dict(ckpt["optimizer"])
            start_epoch = int(ckpt.get("epoch", 1))
            global_step = int(ckpt.get("step", 0))
            start_sample_idx = int(ckpt.get("samples_consumed", 0))
            ckpt_seed = ckpt.get("seed")
            if ckpt_seed is not None and int(ckpt_seed) != cfg.seed:
                print(f"  [警告] 续训 seed 不一致（断点={ckpt_seed}, 当前={cfg.seed}），采样序列可能偏移！")
            tokens_seen = int(ckpt.get("tokens_seen", 0))
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            prior_elapsed_s = float(ckpt.get("elapsed_seconds", 0.0))
            del ckpt
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()

        # 5. 在 GPU 上开启 torch.compile（断点已安全灌入 raw_model）
        use_compile = cfg.use_compile and use_cuda
        model = torch.compile(raw_model) if use_compile else raw_model

        print("=" * 74)
        print(f"  Thymi-2 现代预训练 | 启动: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"  设备: {device} ({gpu_name}, {vram_total_gb:.1f}GB, {gpu_peak_tflops:.0f} TF) | opt={cfg.optimizer} | sched={cfg.scheduler}")
        print(f"  参数量: {n_params/1e6:.2f}M | lr={cfg.learning_rate:.2e} | bs={cfg.batch_size}×{cfg.accumulation_steps} | compile={use_compile} | ckpt_stride={model_cfg.checkpoint_stride}")
        print(f"  样本块: {len(dataset):,} × {cfg.max_seq_len} tok | 总步数: {total_steps:,} | 续训步: {global_step:,} | val_bpt={val_bpt:.3f}")
        print("=" * 74)

        os.makedirs(cfg.out_dir, exist_ok=True)
        session_t0 = time.perf_counter()
        last_saved_step = global_step
        last_eval_step = -1
        log_metric({
            "event": "run_start", "gpu": gpu_name, "vram_total_gb": round(vram_total_gb, 2),
            "params": n_params, "optimizer": cfg.optimizer, "scheduler": cfg.scheduler,
            "lr": cfg.learning_rate, "seq_len": cfg.max_seq_len,
            "use_compile": use_compile, "checkpoint_stride": model_cfg.checkpoint_stride,
            "batch_size": cfg.batch_size, "accum_steps": cfg.accumulation_steps,
            "total_steps": total_steps, "resume_step": global_step,
            "tokens_seen": tokens_seen, "val_bytes_per_token": round(val_bpt, 5),
            "model_cfg": asdict(model_cfg),
        })

        def total_elapsed_s() -> float:
            return prior_elapsed_s + (time.perf_counter() - session_t0)

        def save_resume_checkpoint(cur_epoch: int, cur_samples: int, tag: str = "定时"):
            nonlocal last_saved_step
            if no_save:
                return
            unwrapped = unwrap_model(model)
            if has_nonfinite_params(unwrapped):
                print(f"  [熔断警告] 检测到模型参数含 NaN/Inf，拒绝写入{tag}断点！", flush=True)
                return
            t_sv = time.perf_counter()
            payload = {
                "model": unwrapped.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": cur_epoch,
                "step": global_step,
                "samples_consumed": cur_samples,
                "tokens_seen": tokens_seen,
                "best_val_loss": best_val_loss,
                "elapsed_seconds": total_elapsed_s(),
                "seed": cfg.seed,
                "model_cfg": asdict(model_cfg),
            }
            atomic_save(payload, last_ckpt_path, backup=True)
            save_s = time.perf_counter() - t_sv
            last_saved_step = global_step
            print(f"  [{tag}断点已保存] step={global_step:,}, samples={cur_samples:,}, 耗时={save_s:.1f}s", flush=True)
            log_metric({
                "event": "checkpoint", "tag": tag, "step": global_step,
                "samples_consumed": cur_samples, "tokens_seen": tokens_seen,
                "elapsed_s": round(total_elapsed_s(), 1), "save_s": round(save_s, 2),
            })
            sync_logs()


        # 开局验证一次（用 unwrap_model 防评估尾批触发重编译）
        if val_loader is not None and global_step == 0:
            v_loss, v_s = evaluate(unwrap_model(model), val_loader, device, amp_dtype, use_amp)
            v_ppl = math.exp(min(20.0, v_loss))
            v_bpb = compute_bpb(v_loss, val_bpt)
            bpb_str = f"  val_bpb={v_bpb:.4f}" if v_bpb > 0 else ""
            print(f"  [开局验证] step 0  val_loss={v_loss:.4f}  val_ppl={v_ppl:.1f}{bpb_str}  ({v_s:.1f}s)", flush=True)
            log_metric({
                "event": "eval", "step": 0, "tokens_seen": 0,
                "val_loss": round(v_loss, 5), "val_ppl": round(v_ppl, 2),
                "val_bpb": round(v_bpb, 5), "val_s": round(v_s, 2),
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

                sampler = ResumableRandomSampler(len(dataset), seed=cfg.seed + epoch, start_index=epoch_start_idx)
                dataloader = DataLoader(
                    dataset,
                    batch_size=cfg.batch_size,
                    sampler=sampler,
                    num_workers=cfg.num_workers if use_cuda else 0,
                    pin_memory=use_cuda,
                    drop_last=True,
                )

                pbar = tqdm(dataloader, desc=f"Epoch {epoch}", file=sys.stderr)
                optimizer.zero_grad(set_to_none=True)

                w_steps, w_loss, w_toks, w_gnorm, w_gmax, w_clip, w_data_t = 0, 0.0, 0, 0.0, 0.0, 0, 0.0
                s_loss = torch.zeros((), device=device)
                s_toks, s_samples, micro_count = 0, 0, 0
                t_window = time.perf_counter()
                t_iter = time.perf_counter()

                for X, Y in pbar:
                    w_data_t += time.perf_counter() - t_iter
                    batch_n, n_toks = X.size(0), X.numel()
                    X = X.to(device, non_blocking=True)
                    Y = Y.to(device, non_blocking=True)

                    with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                        _, loss, _ = model(X, targets=Y)

                    s_loss = s_loss + loss.detach()
                    s_toks += n_toks
                    s_samples += batch_n
                    micro_count += 1
                    (loss / cfg.accumulation_steps).backward()

                    if micro_count == cfg.accumulation_steps:
                        gnorm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip))
                        loss_finite = bool(torch.isfinite(s_loss).item())
                        step_loss = float(s_loss.item()) / cfg.accumulation_steps if loss_finite else float("nan")
                        if (not loss_finite) or (not math.isfinite(gnorm)):
                            optimizer.zero_grad(set_to_none=True)
                            committed_samples += s_samples
                            consec_nan_steps += 1
                            s_loss.zero_()
                            s_toks, s_samples, micro_count = 0, 0, 0
                            print(
                                f"  [NaN/Inf 熔断跳过] step={global_step} loss={step_loss} gnorm={gnorm} "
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
                                    f"  [NaN/Inf 连续 {MAX_CONSEC_NAN} 步熔断] 安全中止训练且禁止保存污染权重！",
                                    flush=True,
                                )
                                aborted_nan = True
                                stop_early = True
                                break
                            t_iter = time.perf_counter()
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
                        tokens_seen += s_toks
                        committed_samples += s_samples

                        w_steps += 1
                        w_loss += step_loss
                        w_toks += s_toks
                        w_gnorm += gnorm
                        w_gmax = max(w_gmax, gnorm)
                        w_clip += int(gnorm > cfg.grad_clip)
                        s_loss.zero_()
                        s_toks, s_samples, micro_count = 0, 0, 0

                        if (cfg.log_interval > 0 and global_step % cfg.log_interval == 0) or global_step == 1:
                            dt = max(1e-4, time.perf_counter() - t_window)
                            tps = w_toks / dt
                            step_ms = (dt / max(1, w_steps)) * 1000.0
                            avg_loss = w_loss / max(1, w_steps)
                            ppl = math.exp(min(20.0, avg_loss))
                            clip_pct = w_clip / max(1, w_steps) * 100.0
                            data_pct = min(100.0, w_data_t / dt * 100.0)
                            mfu_pct = (6.0 * n_params * tps / (gpu_peak_tflops * 1e12) * 100.0) if gpu_peak_tflops > 0 else 0.0
                            vram_live = torch.cuda.memory_allocated(dev_idx) / (1024 ** 3) if use_cuda else 0.0
                            vram_peak = torch.cuda.max_memory_allocated(dev_idx) / (1024 ** 3) if use_cuda else 0.0
                            vram_str = f" vram={vram_live:.1f}/{vram_peak:.1f}G" if use_cuda else ""
                            elapsed_now = total_elapsed_s()
                            print(
                                f"step {global_step:>6}/{total_steps} | loss={avg_loss:.4f} ppl={ppl:>6.1f} | "
                                f"lr={lr:.2e} gnorm={w_gnorm/w_steps:.2f}(max {w_gmax:.2f}, clip {clip_pct:>3.0f}%) | "
                                f"{tps/1e3:>5.1f}k tok/s mfu={mfu_pct:>4.1f}% data={data_pct:>4.1f}% pad=0.0% {step_ms:>5.0f}ms/st | "
                                f"seen={tokens_seen/1e9:.3f}B{vram_str} | {fmt_duration(elapsed_now)}",
                                flush=True,
                            )
                            log_metric({
                                "event": "train", "epoch": epoch, "step": global_step,
                                "loss": round(avg_loss, 5), "ppl": round(ppl, 2), "lr": lr,
                                "grad_norm_avg": round(w_gnorm / w_steps, 4), "grad_norm_max": round(w_gmax, 4),
                                "clip_pct": round(clip_pct, 1),
                                "tok_per_s": round(tps, 1), "mfu_pct": round(mfu_pct, 2),
                                "data_wait_pct": round(data_pct, 2), "pad_waste_pct": 0.0,
                                "step_ms": round(step_ms, 1),
                                "tokens_seen": tokens_seen, "samples_consumed": committed_samples,
                                "vram_live_gb": round(vram_live, 3), "vram_peak_gb": round(vram_peak, 3),
                                "elapsed_s": round(elapsed_now, 1),
                            })
                            w_steps, w_loss, w_toks, w_gnorm, w_gmax, w_clip, w_data_t = 0, 0.0, 0, 0.0, 0.0, 0, 0.0
                            t_window = time.perf_counter()

                        t_pause = time.perf_counter()
                        did_pause = False
                        if val_loader is not None and cfg.eval_interval > 0 and global_step % cfg.eval_interval == 0:
                            v_loss, v_s = evaluate(unwrap_model(model), val_loader, device, amp_dtype, use_amp)
                            v_ppl = math.exp(min(20.0, v_loss))
                            v_bpb = compute_bpb(v_loss, val_bpt)
                            improved = math.isfinite(v_loss) and (v_loss < best_val_loss)
                            bpb_str = f"  val_bpb={v_bpb:.4f}" if v_bpb > 0 else ""
                            print(f"  [验证] step {global_step:>6}  val_loss={v_loss:.4f}  val_ppl={v_ppl:.2f}{bpb_str}  ({v_s:.1f}s){' ★ 新低!' if improved else ''}", flush=True)
                            log_metric({
                                "event": "eval", "step": global_step, "tokens_seen": tokens_seen,
                                "val_loss": round(v_loss, 5), "val_ppl": round(v_ppl, 2),
                                "val_bpb": round(v_bpb, 5), "is_best": improved, "val_s": round(v_s, 2),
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
                            save_resume_checkpoint(epoch, committed_samples, tag="定时")
                            did_pause = True

                        if did_pause:
                            t_window += time.perf_counter() - t_pause
                        if max_steps > 0 and global_step >= max_steps:
                            stop_early = True
                            break

                    t_iter = time.perf_counter()

                start_sample_idx = 0
                if stop_early:
                    break
        except KeyboardInterrupt:
            if global_step != last_saved_step and not aborted_nan:
                print("\n  [捕获 Ctrl+C] 正在紧急保存真断点...")
                save_resume_checkpoint(cur_epoch, committed_samples, tag="紧急")
            else:
                print("\n  [捕获 Ctrl+C] 当前断点已是最新，跳过重复保存。")
            return {
                "step": global_step, "tokens_seen": tokens_seen,
                "best_val_loss": best_val_loss, "final_val_loss": None,
            }

        if aborted_nan:
            return {
                "step": global_step,
                "tokens_seen": tokens_seen,
                "best_val_loss": best_val_loss,
                "final_val_loss": None,
                "aborted_nan": True,
            }

        final_val = None
        if val_loader is not None and global_step != last_eval_step:
            final_val, v_s = evaluate(unwrap_model(model), val_loader, device, amp_dtype, use_amp)
            final_ppl = math.exp(min(20.0, final_val))
            final_bpb = compute_bpb(final_val, val_bpt)
            bpb_str = f"  val_bpb={final_bpb:.4f}" if final_bpb > 0 else ""
            print(f"\n  [最终验证] step {global_step:,}  val_loss={final_val:.4f}  val_ppl={final_ppl:.2f}{bpb_str}  ({v_s:.1f}s)")
            log_metric({
                "event": "eval_final", "step": global_step, "tokens_seen": tokens_seen,
                "val_loss": round(final_val, 5), "val_ppl": round(final_ppl, 2),
                "val_bpb": round(final_bpb, 5), "val_s": round(v_s, 2),
                "elapsed_s": round(total_elapsed_s(), 1),
            })
            if math.isfinite(final_val) and final_val < best_val_loss:
                best_val_loss = final_val
                if not no_save and not has_nonfinite_params(unwrap_model(model)):
                    atomic_save(unwrap_model(model).state_dict(), best_ckpt_path)

        if not no_save and not has_nonfinite_params(unwrap_model(model)):
            if global_step != last_saved_step:
                save_resume_checkpoint(cur_epoch, committed_samples, tag="收尾")
            atomic_save(unwrap_model(model).state_dict(), final_ckpt_path)

        return {
            "step": global_step,
            "tokens_seen": tokens_seen,
            "best_val_loss": best_val_loss,
            "final_val_loss": final_val,
        }
    finally:
        sys.stdout = orig_stdout
        for res in (dataset, val_dataset, _log_file, _metrics_file):
            if res is not None:
                try:
                    res.close()
                except Exception:
                    pass


def main():
    args = parse_args()
    mcfg = ModelConfig(max_seq_len=args.seq_len, checkpoint_stride=args.checkpoint_stride)
    cfg = TrainConfig(
        data_path=args.data,
        val_path=args.val_data,
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        accumulation_steps=args.accum_steps,
        max_seq_len=args.seq_len,
        optimizer=args.optimizer,
        scheduler=args.scheduler,
        learning_rate=args.lr,
        epochs=args.epochs,
        eval_samples=args.eval_samples,
        use_compile=(not args.no_compile),
        num_workers=args.num_workers,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        resume=(not args.no_resume),
    )
    run_pretrain(mcfg, cfg, log_dir=args.log_dir, max_steps=args.max_steps, no_save=args.no_save)


if __name__ == "__main__":
    main()