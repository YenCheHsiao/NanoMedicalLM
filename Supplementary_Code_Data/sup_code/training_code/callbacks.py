import os
import csv
import math
from typing import Dict, Any, Optional, List

import torch
from transformers import TrainerCallback, Trainer

from utils import safe_float, safe_ppl


class CSVStatsLogger:
    def __init__(self, path: str, fieldnames: list, append: bool = False):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.path = path
        self.fieldnames = fieldnames

        file_exists = os.path.exists(path)
        mode = "a" if append else "w"

        self.f = open(path, mode, newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=fieldnames)

        # Write header only if new file or overwrite mode
        if (not append) or (not file_exists) or os.path.getsize(path) == 0:
            self.w.writeheader()
            self.f.flush()

    def write(self, row: dict):
        out = {k: row.get(k, "") for k in self.fieldnames}
        self.w.writerow(out)
        self.f.flush()

    def close(self):
        try:
            self.f.flush()
            self.f.close()
        except Exception:
            pass

def load_last_stats_from_csv(csv_path: str):
    """
    Returns:
        last_step (int)
        last_tokens_seen (int)

    If file does not exist or is empty, returns (0, 0).
    """
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        return 0, 0

    last_step = 0
    last_tokens = 0

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            step = row.get("step", "")
            tokens = row.get("tokens_seen", "")

            if step:
                try:
                    last_step = max(last_step, int(float(step)))
                except Exception:
                    pass

            if tokens:
                try:
                    last_tokens = max(last_tokens, int(float(tokens)))
                except Exception:
                    pass

    return last_step, last_tokens

class TokenLinearWarmupCallback(TrainerCallback):
    """
    LR starts at base_lr * start_factor and linearly increases to base_lr over warmup_tokens.
    """
    def __init__(self, warmup_tokens=24000, start_factor=0.1):
        self.warmup_tokens = int(warmup_tokens)
        self.start_factor = float(start_factor)
        self.tokens_seen = 0
        self.base_lrs = None
        self.trainer = None

    def on_train_begin(self, args, state, control, **kwargs):
        trainer = kwargs.get("trainer", None) or self.trainer
        if trainer is None or trainer.optimizer is None:
            return control
        self.base_lrs = [g["lr"] for g in trainer.optimizer.param_groups]
        for g, base_lr in zip(trainer.optimizer.param_groups, self.base_lrs):
            g["lr"] = base_lr * self.start_factor
        print(f"[Warmup] Starting LR = base_lr * {self.start_factor}", flush=True)
        return control

    def on_train_batch_end(self, args, state, control, **kwargs):
        trainer = kwargs.get("trainer", None) or self.trainer
        if trainer is None or trainer.optimizer is None:
            return control

        inputs = kwargs.get("inputs", None)
        if inputs is None:
            return control
        labels = inputs.get("labels", None)
        if labels is None:
            return control

        with torch.no_grad():
            batch_tokens = int((labels != -100).sum().item())
        self.tokens_seen += batch_tokens

        if self.warmup_tokens <= 0:
            return control

        progress = min(1.0, self.tokens_seen / float(self.warmup_tokens))
        for g, base_lr in zip(trainer.optimizer.param_groups, self.base_lrs):
            g["lr"] = base_lr * (self.start_factor + (1.0 - self.start_factor) * progress)
        return control


class Phase3LinearDecayCallback(TrainerCallback):
    """
    Linear LR decay from start_lr -> end_lr over a GLOBAL number of steps.

    This supports PhaseIII being split into multiple Trainer runs by using:
      - total_steps_global: total PhaseIII steps across ALL splits
      - step_base: how many PhaseIII steps have already been completed before this run
    """
    def __init__(self, start_lr: float, end_lr: float, total_steps_global: int, step_base: int = 0):
        self.start_lr = float(start_lr)
        self.end_lr = float(end_lr)
        self.total_steps_global = int(total_steps_global)
        self.step_base = int(step_base)
        self.trainer = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.trainer = kwargs.get("trainer", None) or self.trainer
        if self.trainer is not None and self.trainer.optimizer is not None:
            for g in self.trainer.optimizer.param_groups:
                g["lr"] = self.start_lr

        print(
            f"[PhaseIII LR] start_lr={self.start_lr:.6e} end_lr={self.end_lr:.6e} "
            f"total_steps_global={self.total_steps_global} step_base={self.step_base}",
            flush=True,
        )
        return control

    def on_step_end(self, args, state, control, **kwargs):
        self.trainer = kwargs.get("trainer", None) or self.trainer
        if self.trainer is None or self.trainer.optimizer is None:
            return control
        if self.total_steps_global <= 1:
            return control

        # global phase-III step index (1..total_steps_global)
        local_step = int(state.global_step)
        global_step = self.step_base + local_step
        p = min(1.0, max(0.0, global_step / float(self.total_steps_global)))

        new_lr = self.start_lr + (self.end_lr - self.start_lr) * p
        for g in self.trainer.optimizer.param_groups:
            g["lr"] = new_lr
        return control


class AlternatingTrainValPrintCallback(TrainerCallback):
    def __init__(self,
                 *,
                 phase: str,
                 val_sets: Dict[str, Any],
                 raw_val=None,                    
                 tokenizer=None,                 
                 output_dir: str = ".", 
                 enable_save_outputs: bool = False,
                 save_val_outputs_n: Optional[int] = None,
                 step_offset: int = 0,
                 csv_logger=None,
                 seq_mode: str = "fixed",
                 seq_len_used: Optional[int] = None,
                 no_train_accuracy: bool = False,
    ):
        self.phase = phase
        self.val_sets = val_sets
        self.raw_val = raw_val                  
        self.tokenizer = tokenizer              
        self.output_dir = output_dir  
        self.enable_save_outputs = enable_save_outputs   
        self.save_val_outputs_n = (
            int(save_val_outputs_n) if save_val_outputs_n is not None else None
        )
        self.step_offset = int(step_offset)
        self.trainer = None
        self._running = False
        self.csv = csv_logger
        self.seq_mode = seq_mode
        self.seq_len_used = int(seq_len_used) if seq_len_used is not None else None
        self.no_train_accuracy = bool(no_train_accuracy)

    def _lr(self) -> float:
        if self.trainer is None or getattr(self.trainer, "optimizer", None) is None:
            return float("nan")
        try:
            return float(self.trainer.optimizer.param_groups[0].get("lr", float("nan")))
        except Exception:
            return float("nan")

    def _tokens(self) -> int:
        if self.trainer is None:
            return 0
        return int(getattr(self.trainer, "tokens_seen", 0))
    
    def _get_text(self, ex, keys):
        for k in keys:
            if k in ex:
                return ex[k]
        return ""

    def _eval_one(self, ds, prefix: str) -> Dict[str, float]:
        m = self.trainer.evaluate(eval_dataset=ds, metric_key_prefix=prefix)
        loss = safe_float(m.get(f"{prefix}_loss", float("nan")))
        acc = safe_float(m.get(f"{prefix}_accuracy", float("nan")))
        ppl = safe_ppl(loss)
        return {"loss": loss, "accuracy": acc, "perplexity": ppl}

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None or not getattr(state, "is_world_process_zero", True):
            return
        self.trainer = kwargs.get("trainer", None) or self.trainer
        if self.trainer is None:
            return
    
        if "loss" in logs and logs["loss"] is not None:
            step = int(state.global_step) + self.step_offset
            lr = self._lr()
            tokens = self._tokens()
    
            loss = float(logs["loss"])
            ppl = safe_ppl(loss)
    
            # training accuracy key
            if self.no_train_accuracy:
                acc = float("nan")
            else:
                acc = safe_float(logs.get("train_accuracy", float("nan")))
    
            # token count for accuracy window (from your trainer.log injection)
            train_n_tokens = int(logs.get("train_n_tokens", 0))
    
            base = {
                "phase": self.phase,
                "step": step,
                "lr": lr,
                "tokens_seen": tokens,
                "train_loss": loss,
                "train_accuracy": acc,
                "train_n_tokens": train_n_tokens,   # <--- add this
                "train_perplexity": ppl,
                "seq_mode": self.seq_mode,
            }
            if self.seq_len_used is not None:
                base["seq_len_used"] = self.seq_len_used
    
            print(base, flush=True)
    
            if self.csv:
                row = dict(base)
                row["event"] = "train"
                self.csv.write(row)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not getattr(state, "is_world_process_zero", True):
            return control

        if self._running:
            return control
        self._running = True
        try:
            self.trainer = kwargs.get("trainer", None) or self.trainer
            if self.trainer is None:
                return control

            step = int(state.global_step) + self.step_offset
            lr = self._lr()
            tokens = self._tokens()

            self.trainer.model.eval()
            out = {
                "phase": self.phase,
                "step": step,
                "lr": lr,
                "tokens_seen": tokens,
                "seq_mode": self.seq_mode,
            }
            if self.seq_len_used is not None:
                out["seq_len_used"] = self.seq_len_used

            for name, ds in self.val_sets.items():
                r = self._eval_one(ds, name)
                out[f"{name}_loss"] = r["loss"]
                out[f"{name}_accuracy"] = r["accuracy"]
                out[f"{name}_perplexity"] = r["perplexity"]
            self.trainer.model.train()

            print(out, flush=True)
            if self.csv:
                row = dict(out)
                row["event"] = "eval"
                self.csv.write(row)
                
            # =========================
            # Save validation outputs
            # =========================
            if self.enable_save_outputs and self.raw_val is not None and self.tokenizer is not None:
            
                save_path = os.path.join(
                    self.output_dir,
                    f"val_outputs_step_{step}.csv"
                )
            
                rows = []
            
                model = self.trainer.model
                device = next(model.parameters()).device
                model.eval()
            
                total_val = len(self.raw_val)

                if self.save_val_outputs_n is None:
                    n_to_use = total_val
                else:
                    requested_n = max(0, int(self.save_val_outputs_n))
                    n_to_use = min(requested_n, total_val)
                
                    if requested_n > total_val:
                        print(
                            f"[SaveValOutputs] requested {requested_n} validation examples, "
                            f"but only {total_val} are available. Using all {total_val}.",
                            flush=True,
                        )
                
                print(
                    f"[SaveValOutputs] using {n_to_use}/{total_val} validation examples "
                    f"for step {step}",
                    flush=True,
                )
                
                for ex in self.raw_val.select(range(n_to_use)) if hasattr(self.raw_val, "select") else self.raw_val[:n_to_use]:
            
                    question = self._get_text(ex, ["question", "input", "prompt"])
                    answer = self._get_text(ex, ["answer", "output", "label"])
            
                    prompt = f"<|user|>\n{question}\n<|assistant|>\n"
            
                    inputs = self.tokenizer(
                        prompt,
                        return_tensors="pt",
                        truncation=True
                    )
                    inputs.pop("token_type_ids", None)
                    inputs = {k: v.to(device) for k, v in inputs.items()}
            
                    with torch.no_grad():
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=512,
                            do_sample=False,
                            use_cache=False,
                        )
            
                    text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
                    # Extract only assistant response
                    if "<|assistant|>" in text:
                        response = text.split("<|assistant|>")[-1].strip()
                    else:
                        response = text.strip()
            
                    rows.append([question, response, answer])
            
                with open(save_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(["question", "model_response", "ground_truth"])
                    writer.writerows(rows)
            
                print(f"[Saved] {save_path}", flush=True)

            return control
        finally:
            self._running = False


def print_step0_val_only(trainer: Trainer, phase: str, val_sets: Dict[str, Any], step_offset: int = 0, csv_logger: Optional[CSVStatsLogger] = None, seq_mode: str = "fixed", seq_len_used: Optional[int] = None):
    trainer.model.eval()
    out = {
        "phase": phase,
        "step": 0 + step_offset,
        "lr": float("nan"),
        "tokens_seen": int(getattr(trainer, "tokens_seen", 0)),
        "seq_mode": seq_mode,
    }
    if seq_len_used is not None:
        out["seq_len_used"] = int(seq_len_used)

    for name, ds in val_sets.items():
        m = trainer.evaluate(eval_dataset=ds, metric_key_prefix=name)
        vloss = safe_float(m.get(f"{name}_loss", float("nan")))
        vacc = safe_float(m.get(f"{name}_accuracy", float("nan")))
        vppl = safe_ppl(vloss)
        out[f"{name}_loss"] = vloss
        out[f"{name}_accuracy"] = vacc
        out[f"{name}_perplexity"] = vppl

    print(out, flush=True)
    if csv_logger:
        row = dict(out)
        row["event"] = "step0_val"
        csv_logger.write(row)

    trainer.model.train()
        
class WarmupCosineReturnCallback(TrainerCallback):
    """
    Custom LR schedule:

    start_lr -> max_lr during warmup
    max_lr   -> start_lr by cosine decay

    on_step_begin sets the LR used by the current optimizer step.
    on_step_end sets it again after HF scheduler.step(), so logging shows
    the custom LR instead of HF's constant max_lr.
    """

    def __init__(self, start_lr, max_lr, warmup_steps, total_steps):
        self.start_lr = float(start_lr)
        self.max_lr = float(max_lr)
        self.warmup_steps = int(warmup_steps)
        self.total_steps = int(total_steps)
        self.cosine_steps = max(1, self.total_steps - self.warmup_steps)

    def _lr_for_step(self, step: int) -> float:
        step = int(step)

        if step < self.warmup_steps:
            progress = step / max(1, self.warmup_steps)
            return self.start_lr + (self.max_lr - self.start_lr) * progress

        decay_step = step - self.warmup_steps
        progress = min(1.0, max(0.0, decay_step / float(self.cosine_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))

        return self.start_lr + (self.max_lr - self.start_lr) * cosine

    def _set_lr(self, optimizer, lr):
        if optimizer is None:
            return
        for g in optimizer.param_groups:
            g["lr"] = float(lr)

    def on_train_begin(self, args, state, control, optimizer=None, **kwargs):
        lr = self._lr_for_step(int(state.global_step))
        self._set_lr(optimizer, lr)
        print(
            f"[WarmupCosineReturn] init step={int(state.global_step)} lr={lr:.6e}",
            flush=True,
        )
        return control

    def on_step_begin(self, args, state, control, optimizer=None, **kwargs):
        # LR used for the current optimizer step.
        lr = self._lr_for_step(int(state.global_step))
        self._set_lr(optimizer, lr)
        return control

    def on_step_end(self, args, state, control, optimizer=None, **kwargs):
        # HF scheduler.step() may have reset LR.
        # Re-apply custom LR so logging sees the correct value.
        lr = self._lr_for_step(int(state.global_step))
        self._set_lr(optimizer, lr)
        return control
        
class WarmupCosineTailCallback(TrainerCallback):
    """
    LR schedule:

    start_lr → linear warmup → max_lr
    max_lr   → cosine decay  → tail_lr
    tail_lr  → constant tail

    This schedule is used in many LLM trainings.
    """

    def __init__(
        self,
        start_lr: float,
        max_lr: float,
        tail_lr: float,
        warmup_steps: int,
        total_steps: int,
        tail_ratio: float = 0.1,
    ):
        self.start_lr = float(start_lr)
        self.max_lr = float(max_lr)
        self.tail_lr = float(tail_lr)

        self.warmup_steps = int(warmup_steps)
        self.total_steps = int(total_steps)

        self.tail_steps = int(total_steps * tail_ratio)
        self.cosine_steps = max(1, total_steps - warmup_steps - self.tail_steps)

    def _set_lr(self, optimizer, lr):
        for g in optimizer.param_groups:
            g["lr"] = float(lr)
        
    def _lr_for_step(self, step: int) -> float:
        step = int(step)
    
        if step < self.warmup_steps:
            progress = step / max(1, self.warmup_steps)
            return self.start_lr + (self.max_lr - self.start_lr) * progress
    
        elif step < self.warmup_steps + self.cosine_steps:
            decay_step = step - self.warmup_steps
            progress = decay_step / self.cosine_steps
            progress = min(1.0, max(0.0, progress))
    
            cosine = 0.5 * (1 + math.cos(math.pi * progress))
            return self.tail_lr + (self.max_lr - self.tail_lr) * cosine
    
        else:
            return self.tail_lr
    
    
    def on_train_begin(self, args, state, control, optimizer=None, **kwargs):
        lr = self._lr_for_step(int(state.global_step))
        self._set_lr(optimizer, lr)
        print(
            f"[WarmupCosineTail] init step={int(state.global_step)} lr={lr:.6e}",
            flush=True,
        )
        return control
    
    
    def on_step_begin(self, args, state, control, optimizer=None, **kwargs):
        lr = self._lr_for_step(int(state.global_step))
        self._set_lr(optimizer, lr)
        return control
    
    
    def on_step_end(self, args, state, control, optimizer=None, **kwargs):
        lr = self._lr_for_step(int(state.global_step))
        self._set_lr(optimizer, lr)
        return control