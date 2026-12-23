#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import math
from typing import Dict, Any, Optional, Tuple

from transformers import TrainingArguments

from utils import ensure_dir
from metrics import compute_metrics, preprocess_logits_for_metrics
from trainer_ext import TokenCountingTrainer
from callbacks import print_step0_val_only


def run_phase(
    *,
    phase_name: str,
    model,
    tokenizer,
    train_ds_tok,
    primary_eval_ds_tok,
    all_val_tok: Dict[str, Any],
    args,
    output_dir: str,
    shuffle_train: bool,
    lr: float,
    lr_scheduler: str,
    callbacks,
    start_tokens_seen: int,
    step_offset: int,
    epochs: int,
    csv_logger=None,
    data_collator=None,
    seq_mode: str = "fixed",
    seq_len_used: Optional[int] = None,
    resume_from_checkpoint: Optional[str] = None,
    do_initial_eval: bool = True,
) -> Tuple[int, int, int]:
    """
    Returns:
        new_step_offset: previous step_offset + trainer.state.global_step
        new_tokens_seen: trainer.tokens_seen
        local_phase_steps: trainer.state.global_step for this trainer run
    """
    training_args_kwargs  = dict(
        output_dir=output_dir,
        logging_strategy=args.logging_strategy,
        logging_first_step=True,
        eval_strategy=args.eval_strategy,
        save_strategy=args.save_strategy,
        num_train_epochs=epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        per_device_eval_batch_size=args.eval_batch_size,
        learning_rate=lr,
        weight_decay=args.weight_decay,
        adam_beta1=args.Adam_beta1,
        adam_beta2=args.Adam_beta2,
        max_grad_norm=args.max_grad_norm,
        lr_scheduler_type=lr_scheduler,
        warmup_steps=args.warmup_steps,
        save_total_limit=args.save_total_limit,
        report_to="none",
        disable_tqdm=True,
        log_level="error",
        log_level_replica="error",
        load_best_model_at_end=(args.save_strategy != "no"),
        seed=int(getattr(args, "seed", 0)),
        data_seed=int(getattr(args, "seed", 0)),
        remove_unused_columns=False,
    )
    
    if args.logging_strategy == "steps":
        training_args_kwargs["logging_steps"] = args.log_stride

    if args.eval_strategy == "steps":
        training_args_kwargs["eval_steps"] = args.eval_stride

    if args.save_strategy == "steps":
        training_args_kwargs["save_steps"] = args.save_stride

    training_args = TrainingArguments(**training_args_kwargs)

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_ds_tok,
        eval_dataset=primary_eval_ds_tok,
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        callbacks=callbacks,
        data_collator=data_collator,
    )

    try:
        trainer = TokenCountingTrainer(
            processing_class=tokenizer,
            shuffle_train=shuffle_train,
            start_tokens_seen=start_tokens_seen,
            no_train_accuracy=bool(args.no_train_accuracy),
            **trainer_kwargs,
        )
    except TypeError:
        trainer = TokenCountingTrainer(
            tokenizer=tokenizer,
            shuffle_train=shuffle_train,
            start_tokens_seen=start_tokens_seen,
            no_train_accuracy=bool(args.no_train_accuracy),
            **trainer_kwargs,
        )

    for cb in callbacks:
        if hasattr(cb, "trainer"):
            cb.trainer = trainer

    if do_initial_eval:
        print_step0_val_only(
            trainer,
            phase=phase_name,
            val_sets=all_val_tok,
            step_offset=step_offset,
            csv_logger=csv_logger,
            seq_mode=seq_mode,
            seq_len_used=seq_len_used,
        )

    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    t1 = time.time()

    wall = t1 - t0
    h = int(wall // 3600)
    m = int((wall % 3600) // 60)
    s = int(wall % 60)
    print(f"[{phase_name}] wall time: {wall:.2f}s ({h:02d}:{m:02d}:{s:02d})", flush=True)

    final_dir = os.path.join(output_dir, "final_model")
    ensure_dir(final_dir)
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"[{phase_name}] saved final_model -> {final_dir}", flush=True)

    new_tokens = int(getattr(trainer, "tokens_seen", 0))
    local_phase_steps = int(trainer.state.global_step)
    new_step_offset = step_offset + local_phase_steps
    return new_step_offset, new_tokens, local_phase_steps

def estimate_steps_single_process(
    num_examples: int,
    epochs: int,
    batch_size: int,
    grad_accum_steps: int,
) -> int:
    """
    Estimate Trainer global_step for single-process training with:
      per_device_train_batch_size = batch_size
      gradient_accumulation_steps = grad_accum_steps

    global_step counts optimizer-update steps, so:

      steps_per_epoch ≈ ceil(num_examples / (batch_size * grad_accum_steps))
    """
    batch_size = max(1, int(batch_size))
    grad_accum_steps = max(1, int(grad_accum_steps))
    epochs = max(1, int(epochs))

    effective_batch = batch_size * grad_accum_steps
    steps_per_epoch = int(math.ceil(num_examples / float(effective_batch)))
    return int(steps_per_epoch * epochs)