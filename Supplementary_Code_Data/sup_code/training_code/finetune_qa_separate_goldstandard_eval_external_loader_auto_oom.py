#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import warnings
import logging
import random
import argparse
import importlib
import gc

import numpy as np
import torch

# Silence
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["HF_DATASETS_DISABLE_PROGRESS_BAR"] = "1"

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="`torch_dtype` is deprecated!.*")
warnings.filterwarnings("ignore", message="Detected kernel version.*below the recommended minimum.*")

logging.basicConfig(level=logging.ERROR)
for name in ["transformers", "datasets", "accelerate", "deepspeed", "torch.distributed"]:
    logging.getLogger(name).setLevel(logging.ERROR)

from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging
from datasets.utils.logging import disable_progress_bar as ds_disable_progress_bar

from utils import dtype_from_str, ensure_dir, dump_json, count_parameters
from collators import DynamicBatchCollator
from callbacks import (
    CSVStatsLogger,
    load_last_stats_from_csv,
    WarmupCosineReturnCallback,
    WarmupCosineTailCallback,
    AlternatingTrainValPrintCallback,
)
from phase_runner import run_phase, estimate_steps_single_process
from keyword_eval_data import load_keyword_eval_dataset
from data_qa import (
    build_hf_dataset_from_mixed_jsonl,
    tokenize_fixed_length_mixed_masked,
    tokenize_dynamic_unpadded_mixed_masked,
    USER_TAG,
    ASSISTANT_TAG,
    END_TAG,
    THOUGHT_TAG,
    ANSWER_TAG,
)


def add_qa_special_tokens(tokenizer, model):
    """
    Ensure tokenizer knows:
      <|user|>, <|assistant|>, <|endoftext|>

    Resize embeddings if new tokens are added.
    """
    existing_specials = set(tokenizer.all_special_tokens)
    to_add = []

    for tok in [USER_TAG, ASSISTANT_TAG, END_TAG, THOUGHT_TAG, ANSWER_TAG]:
        if tok not in existing_specials:
            to_add.append(tok)

    num_added = 0
    if to_add:
        num_added = tokenizer.add_special_tokens(
            {"additional_special_tokens": to_add}
        )

    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.pad_token = END_TAG

    if num_added > 0:
        model.resize_token_embeddings(len(tokenizer))

    return num_added


def select_model_class(model_module: str):
    """
    Dynamically import CustomTransformerForCausalLM from the specified
    Python module.

    Example:
        model_module="save_Model_2Kvocab_GK_5w1h2ex_CoT_conv_all"
    """
    model_module = model_module.removesuffix(".py")

    module = importlib.import_module(model_module)

    if not hasattr(module, "CustomTransformerForCausalLM"):
        raise AttributeError(
            f"Module '{model_module}' does not contain "
            "'CustomTransformerForCausalLM'."
        )

    return module.CustomTransformerForCausalLM

def main():
    ds_disable_progress_bar()
    hf_logging.set_verbosity_error()

    parser = argparse.ArgumentParser()

    # Model / tokenization
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument(
        "--custom_model_module",
        type=str,
        required=True,
        help=(
            "Python module containing CustomTransformerForCausalLM. "
            "Give the module name without .py."
        ),
    )
    parser.add_argument("--seq_len", type=int, default=4096)
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float16", "bfloat16"])

    # Data
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--val_file", type=str, required=True)

    # Dynamic batching
    parser.add_argument("--dynamic_batching", action="store_true")
    parser.add_argument("--dynamic_max_seq_len", type=int, default=4096)

    # Optimization
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument(
        "--lr_schedule",
        type=str,
        default="none",
        choices=[
            "none",
            "warmup_linear",
            "warmup_cosine",
            "warmup_cosine_tail",
        ],
    )
    parser.add_argument("--start_lr", type=float, default=1e-5)
    parser.add_argument("--max_lr", type=float, default=1e-4)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--tail_lr", type=float, default=1e-5)
    parser.add_argument("--cosine_tail_ratio", type=float, default=0.1)

    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--eval_batch_size", type=int, default=1)

    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--Adam_beta1", type=float, default=0.9)
    parser.add_argument("--Adam_beta2", type=float, default=0.999)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

   # Logging / eval / save strategy
    parser.add_argument(
        "--logging_strategy",
        type=str,
        choices=["steps", "epoch"],
        default="steps",
        help="Whether to log by steps or by epoch.",
    )
    parser.add_argument(
        "--eval_strategy",
        type=str,
        choices=["steps", "epoch"],
        default="steps",
        help="Whether to evaluate by steps or by epoch.",
    )
    parser.add_argument(
        "--save_strategy",
        type=str,
        choices=["steps", "epoch", "no"],
        default="steps",
        help="Whether to save checkpoints by steps, epoch, or not save checkpoints.",
    )
    parser.add_argument(
        "--log_stride",
        type=int,
        default=50,
        help="Used only when logging_strategy=steps.",
    )
    parser.add_argument(
        "--eval_stride",
        type=int,
        default=50,
        help="Used only when eval_strategy=steps.",
    )
    parser.add_argument(
        "--save_stride",
        type=int,
        default=50,
        help="Used only when save_strategy=steps.",
    )
    parser.add_argument("--save_total_limit", type=int, default=1)
    parser.add_argument(
        "--save_val_outputs",
        action="store_true",
        help="Save model generations on validation set to CSV at each eval step."
    )
    parser.add_argument(
        "--save_val_outputs_n",
        type=int,
        default=None,
        help="Number of validation examples to generate and save at each eval. Default: all."
    )
    parser.add_argument(
        "--enable_keyword_eval",
        action="store_true",
        help="Enable generation-based keyword evaluation at each eval step."
    )
    parser.add_argument(
        "--keyword_eval_file",
        type=str,
        default=None,
        help=(
            "Path to a separate GoldStandard dataset for keyword evaluation. "
            "This does not replace --val_file, which is still used for loss/perplexity. "
            "Expected columns include question, answer, and keywords."
        ),
    )
    parser.add_argument(
        "--keyword_eval_n",
        type=int,
        default=None,
        help="Number of validation examples for keyword evaluation. Default: use --save_val_outputs_n if set, otherwise all."
    )
    parser.add_argument(
        "--keyword_eval_max_new_tokens",
        type=int,
        default=512,
        help="Maximum new tokens to generate for keyword evaluation."
    )

    # Shuffle
    parser.add_argument("--shuffle_train", action="store_true")
    parser.add_argument("--no_shuffle_train", action="store_true")

    parser.add_argument(
        "--no_train_accuracy",
        action="store_true",
        help="Disable computing/logging training accuracy (validation accuracy still computed).",
    )

    # Resume
    parser.add_argument("--resume_checkpoint", type=str, default=None)
    parser.add_argument("--resume_step_offset", type=int, default=0)
    parser.add_argument("--resume_tokens_seen", type=int, default=0)
    parser.add_argument("--append_csv", action="store_true")

    # Output
    parser.add_argument("--output_root", type=str, required=True)
    parser.add_argument("--run_name", type=str, default="run")
    
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed. Default: 0, same as original code.",
    )

    args = parser.parse_args()
    
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    
    print(f"[Seed] seed={int(args.seed)}", flush=True)

    shuffle_train = True
    if args.shuffle_train:
        shuffle_train = True
    if args.no_shuffle_train:
        shuffle_train = False

    print(f"[Shuffle] train={shuffle_train}", flush=True)
    print(f"[Dynamic] dynamic_batching={bool(args.dynamic_batching)} dynamic_max_seq_len={args.dynamic_max_seq_len}", flush=True)

    CustomTransformerForCausalLM = select_model_class(
        args.custom_model_module
    )
    model_type_name = ""

    # Avoid tied-weight compatibility errors with newer Transformers
    CustomTransformerForCausalLM._tied_weights_keys = []
    CustomTransformerForCausalLM.all_tied_weights_keys = {}
    
    def safe_tie_weights(self, *args, **kwargs):
        return None
    
    CustomTransformerForCausalLM.tie_weights = safe_tie_weights
    
    torch_dtype = dtype_from_str(args.dtype)
    load_path = args.resume_checkpoint if args.resume_checkpoint is not None else args.model_name
    
    model = CustomTransformerForCausalLM.from_pretrained(load_path, torch_dtype=torch_dtype)
    
    model._tied_weights_keys = []
    model.all_tied_weights_keys = {}
    
    tokenizer = AutoTokenizer.from_pretrained(load_path)

    num_added = add_qa_special_tokens(tokenizer, model)

    print(f"[Tokenizer] added_special_tokens={num_added}", flush=True)
    print(f"[Args] seq_len={args.seq_len}", flush=True)
    print(count_parameters(model), flush=True)

    # Load datasets
    raw_train = build_hf_dataset_from_mixed_jsonl(args.train_file)
    raw_val = build_hf_dataset_from_mixed_jsonl(args.val_file)

    print(f"[Data] train examples = {len(raw_train)}", flush=True)
    print(f"[Data] val examples   = {len(raw_val)}", flush=True)

    raw_keyword_eval = None
    if args.enable_keyword_eval:
        if args.keyword_eval_file is not None:
            raw_keyword_eval = load_keyword_eval_dataset(args.keyword_eval_file)
            print(f"[KeywordEval Data] file = {args.keyword_eval_file}", flush=True)
            print(f"[KeywordEval Data] examples = {len(raw_keyword_eval)}", flush=True)
        else:
            raw_keyword_eval = raw_val
            print(
                "[KeywordEval Data] no --keyword_eval_file provided; using --val_file for keyword evaluation",
                flush=True,
            )

    # Tokenize
    if bool(args.dynamic_batching):
        train_tok = tokenize_dynamic_unpadded_mixed_masked(
            raw_train,
            tokenizer,
            int(args.dynamic_max_seq_len),
            desc="Tokenize train (dynamic)",
        )
        train_collator = DynamicBatchCollator(tokenizer)
        seq_mode = "dynamic"
        seq_len_used = None
    else:
        train_tok = tokenize_fixed_length_mixed_masked(
            raw_train,
            tokenizer,
            int(args.seq_len),
            desc="Tokenize train (fixed)",
        )
        train_collator = None
        seq_mode = "fixed"
        seq_len_used = int(args.seq_len)

    val_tok = tokenize_fixed_length_mixed_masked(
        raw_val,
        tokenizer,
        int(args.seq_len),
        desc="Tokenize val (fixed)",
    )

    all_val_tok = {"val1": val_tok}

    total_steps = estimate_steps_single_process(
        len(train_tok),
        int(args.epochs),
        int(args.batch_size),
        int(args.grad_accum_steps),
    )
    
    print(f"[LR] total_steps={total_steps}", flush=True)

    # Output
    run_dir = os.path.join(args.output_root, f"{args.run_name}{('-' + model_type_name) if model_type_name else ''}")
    ensure_dir(run_dir)

    meta_path = os.path.join(run_dir, "controls_meta.json")
    dump_json(meta_path, {
        "train_file": args.train_file,
        "val_file": args.val_file,
        "seq_len": int(args.seq_len),
        "dynamic_batching": bool(args.dynamic_batching),
        "dynamic_max_seq_len": int(args.dynamic_max_seq_len),
        "keyword_eval": {
            "enabled": bool(args.enable_keyword_eval),
            "keyword_eval_file": args.keyword_eval_file,
            "keyword_eval_n": args.keyword_eval_n,
            "keyword_eval_max_new_tokens": int(args.keyword_eval_max_new_tokens),
        },
        "format": {
            "user_tag": USER_TAG,
            "assistant_tag": ASSISTANT_TAG,
            "end_tag": END_TAG,
            "masked_prompt": True,
        },
    })
    print(f"[META] wrote: {meta_path}", flush=True)

    stats_csv_path = os.path.join(run_dir, "all_stats.csv")
    fieldnames = [
        "phase", "step", "lr", "tokens_seen",
        "train_loss", "train_accuracy", "train_n_tokens", "train_perplexity",
        "val1_loss", "val1_accuracy", "val1_perplexity",
        # "val2_loss", "val2_accuracy", "val2_perplexity",
        # "val3_loss", "val3_accuracy", "val3_perplexity",
        "keyword_correct", "keyword_fail", "keyword_total",
        "keyword_correct_over_total", "keyword_accuracy",
        "keyword_total_generation_time_sec", "keyword_total_generated_tokens",
        "keyword_avg_token_per_second",
        "event", "seq_mode", "seq_len_used"
    ]

    if args.append_csv:
        csv_step_offset, csv_tokens_seen = load_last_stats_from_csv(stats_csv_path)
    else:
        csv_step_offset, csv_tokens_seen = 0, 0

    csv_logger = CSVStatsLogger(stats_csv_path, fieldnames, append=args.append_csv)

    if args.resume_checkpoint is not None:
        # Hugging Face Trainer already restores state.global_step from checkpoint.
        # Do NOT add CSV step offset, otherwise steps are double-counted.
        step_offset = 0
    else:
        step_offset = (
            int(args.resume_step_offset)
            if int(args.resume_step_offset) > 0
            else int(csv_step_offset)
        )
    
    tokens_seen = (
        int(args.resume_tokens_seen)
        if int(args.resume_tokens_seen) > 0
        else int(csv_tokens_seen)
    )

    if args.append_csv:
        print(f"[STATS] appending CSV to: {stats_csv_path}", flush=True)
        print(f"[STATS] csv_step_offset={csv_step_offset}", flush=True)
        print(f"[STATS] csv_tokens_seen={csv_tokens_seen}", flush=True)
    else:
        print(f"[STATS] writing new CSV to: {stats_csv_path}", flush=True)

    print(f"[INIT] step_offset={step_offset}", flush=True)
    print(f"[INIT] tokens_seen={tokens_seen}", flush=True)

    train_dir = os.path.join(run_dir, "train")
    ensure_dir(train_dir)

    lr_callbacks = []
    
    if args.lr_schedule == "warmup_cosine":
        lr_callbacks.append(
            WarmupCosineReturnCallback(
                start_lr=args.start_lr,
                max_lr=args.max_lr,
                warmup_steps=args.warmup_steps,
                total_steps=total_steps,
            )
        )
    elif args.lr_schedule == "warmup_cosine_tail":
        lr_callbacks.append(
            WarmupCosineTailCallback(
                start_lr=args.start_lr,
                max_lr=args.max_lr,
                tail_lr=args.tail_lr,
                warmup_steps=args.warmup_steps,
                total_steps=total_steps,
                tail_ratio=args.cosine_tail_ratio,
            )
        )

    alt_cb = AlternatingTrainValPrintCallback(
        phase="FinetuneQA",
        val_sets=all_val_tok,
        raw_val=raw_val if args.save_val_outputs else None,
        tokenizer=tokenizer if args.save_val_outputs else None,
        output_dir=run_dir,
        enable_save_outputs=bool(args.save_val_outputs),
        save_val_outputs_n=args.save_val_outputs_n,
        step_offset=step_offset,
        csv_logger=csv_logger,
        seq_mode=seq_mode,
        seq_len_used=seq_len_used,
        no_train_accuracy=bool(args.no_train_accuracy),
    )

    trainer_callbacks = []

    if args.enable_keyword_eval:
        from keyword_eval_callbacks import KeywordGenerationEvalCallback

        keyword_eval_n = args.keyword_eval_n

        trainer_callbacks.append(
            KeywordGenerationEvalCallback(
                phase="FinetuneQA",
                raw_val=raw_keyword_eval,
                tokenizer=tokenizer,
                output_dir=run_dir,
                csv_logger=csv_logger,
                save_n=keyword_eval_n,
                step_offset=step_offset,
                max_new_tokens=args.keyword_eval_max_new_tokens,
                seq_mode=seq_mode,
                seq_len_used=seq_len_used,
            )
        )
        print(
            f"[KeywordEval] enabled=True file={args.keyword_eval_file if args.keyword_eval_file is not None else args.val_file} "
            f"n={keyword_eval_n if keyword_eval_n is not None else 'all'} "
            f"max_new_tokens={args.keyword_eval_max_new_tokens}",
            flush=True,
        )
    else:
        print("[KeywordEval] enabled=False", flush=True)

    trainer_callbacks.append(alt_cb)
    trainer_callbacks.extend(lr_callbacks)
    
    # Map your CLI choice to the scheduler used by TrainingArguments
    if args.lr_schedule == "warmup_linear":
        trainer_lr_scheduler = "linear"
    elif args.lr_schedule == "warmup_cosine":
        trainer_lr_scheduler = "constant"
    elif args.lr_schedule == "none":
        trainer_lr_scheduler = "constant"
    elif args.lr_schedule == "warmup_cosine_tail":
        trainer_lr_scheduler = "constant"   # keep HF scheduler constant; tail handled by callback
    else:
        trainer_lr_scheduler = "constant"

    while True:
        try:
            step_offset, tokens_seen, _ = run_phase(
                phase_name="FinetuneQA",
                model=model,
                tokenizer=tokenizer,
                train_ds_tok=train_tok,
                primary_eval_ds_tok=val_tok,
                all_val_tok=all_val_tok,
                args=args,
                output_dir=train_dir,
                shuffle_train=shuffle_train,
                lr=args.max_lr,
                lr_scheduler=trainer_lr_scheduler,
                callbacks=trainer_callbacks,
                start_tokens_seen=tokens_seen,
                step_offset=step_offset,
                epochs=args.epochs,
                csv_logger=csv_logger,
                data_collator=train_collator,
                seq_mode=seq_mode,
                seq_len_used=seq_len_used,
                resume_from_checkpoint=args.resume_checkpoint,
                do_initial_eval=(args.resume_checkpoint is None),
            )
            break

        except RuntimeError as exc:
            error_text = str(exc).lower()
            is_cuda_oom = (
                isinstance(exc, torch.cuda.OutOfMemoryError)
                or "cuda out of memory" in error_text
                or "cuda error: out of memory" in error_text
            )

            if not is_cuda_oom:
                raise

            current_batch_size = int(args.batch_size)
            if current_batch_size <= 1:
                print(
                    "[OOM] CUDA out of memory still occurred with batch_size=1. Stopping.",
                    flush=True,
                )
                raise

            new_batch_size = max(1, current_batch_size // 2)
            print(
                f"[OOM] CUDA out of memory with batch_size={current_batch_size}. "
                f"Retrying with batch_size={new_batch_size}.",
                flush=True,
            )

            args.batch_size = new_batch_size
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            total_steps = estimate_steps_single_process(
                len(train_tok),
                int(args.epochs),
                int(args.batch_size),
                int(args.grad_accum_steps),
            )
            print(f"[LR] recalculated total_steps={total_steps}", flush=True)

            for callback in lr_callbacks:
                if hasattr(callback, "total_steps"):
                    callback.total_steps = total_steps

    print(f"[DONE] total_steps={step_offset} total_tokens_seen={tokens_seen}", flush=True)
    print(f"[DONE] outputs in: {run_dir}", flush=True)

    csv_logger.close()


if __name__ == "__main__":
    main()