import os
import csv
import json
import re
import time
from typing import Optional

import torch
from transformers import TrainerCallback


def get_keywords(example):
    kws = example.get("keywords", [])
    if kws is None:
        return []
    if isinstance(kws, str):
        try:
            kws = json.loads(kws)
        except Exception:
            kws = [kws]
    return [str(k).strip() for k in kws if str(k).strip()]


def evaluate_by_keywords(response, keywords):
    response = response.lower()
    matched = []

    for kw in keywords:
        pattern = re.escape(kw.lower())
        if re.search(pattern, response):
            matched.append(kw)

    is_correct = int(len(matched) == len(keywords) and len(keywords) > 0)
    return is_correct, matched


def get_text(example, keys):
    for k in keys:
        v = example.get(k, None)
        if v is not None:
            return str(v)
    return ""


def iter_first_n(dataset, n_to_use):
    if hasattr(dataset, "select"):
        return dataset.select(range(n_to_use))
    return dataset[:n_to_use]


class KeywordGenerationEvalCallback(TrainerCallback):
    """
    Generation-based keyword evaluation callback.

    This is intentionally separate from callbacks.py so the original training/eval
    callback can remain unchanged. Enable it from argparse in the main script.
    """

    def __init__(
        self,
        *,
        phase: str,
        raw_val,
        tokenizer,
        output_dir: str = ".",
        csv_logger=None,
        save_n: Optional[int] = None,
        step_offset: int = 0,
        max_new_tokens: int = 512,
        seq_mode: str = "fixed",
        seq_len_used: Optional[int] = None,
    ):
        self.phase = phase
        self.raw_val = raw_val
        self.tokenizer = tokenizer
        self.output_dir = output_dir
        self.csv = csv_logger
        self.save_n = int(save_n) if save_n is not None else None
        self.step_offset = int(step_offset)
        self.max_new_tokens = int(max_new_tokens)
        self.seq_mode = seq_mode
        self.seq_len_used = int(seq_len_used) if seq_len_used is not None else None

        self.trainer = None
        self._running = False
        self._done_steps = set()

    @torch.no_grad()
    def _generate_one(self, model, prompt, device):
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
        )
        inputs.pop("token_type_ids", None)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        input_len = inputs["input_ids"].shape[1]

        pad_token_id = self.tokenizer.pad_token_id
        if self.tokenizer.eos_token_id is not None:
            pad_token_id = self.tokenizer.eos_token_id

        start_time = time.time()
        outputs = model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=pad_token_id,
            use_cache=False,
        )
        gen_time = time.time() - start_time

        output_len = outputs[0].shape[0]
        generated_tokens = max(0, output_len - input_len)

        generated_ids = outputs[0][input_len:]
        response = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        return response, gen_time, generated_tokens

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not getattr(state, "is_world_process_zero", True):
            return control

        if self._running:
            return control

        self.trainer = kwargs.get("trainer", None) or self.trainer
        if self.trainer is None or self.raw_val is None or self.tokenizer is None:
            return control

        step = int(state.global_step) + self.step_offset
        if step in self._done_steps:
            return control

        self._running = True
        self._done_steps.add(step)

        was_training = self.trainer.model.training
        model = self.trainer.model
        device = next(model.parameters()).device
        model.eval()

        try:
            total_val = len(self.raw_val)
            if self.save_n is None:
                n_to_use = total_val
            else:
                requested_n = max(0, int(self.save_n))
                n_to_use = min(requested_n, total_val)
                if requested_n > total_val:
                    print(
                        f"[KeywordEval] requested {requested_n} validation examples, "
                        f"but only {total_val} are available. Using all {total_val}.",
                        flush=True,
                    )

            print(
                f"[KeywordEval] using {n_to_use}/{total_val} validation examples for step {step}",
                flush=True,
            )

            rows = []
            correct_count = 0
            total_generation_time = 0.0
            total_generated_tokens = 0

            for i, ex in enumerate(iter_first_n(self.raw_val, n_to_use), 1):
                question = get_text(ex, ["question", "input", "prompt"])
                answer = get_text(ex, ["answer", "output", "label"])
                keywords = get_keywords(ex)

                prompt = f"<|user|>\n{question}\n<|assistant|>\n"

                response, gen_time, generated_tokens = self._generate_one(
                    model=model,
                    prompt=prompt,
                    device=device,
                )

                is_correct, matched_keywords = evaluate_by_keywords(response, keywords)

                correct_count += is_correct
                total_generation_time += gen_time
                total_generated_tokens += generated_tokens

                token_per_second = generated_tokens / gen_time if gen_time > 0 else None

                rows.append({
                    "question": question,
                    "model_response": response,
                    "ground_truth": answer,
                    "keywords": keywords,
                    "matched_keywords": matched_keywords,
                    "is_correct": is_correct,
                    "generation_time_sec": gen_time,
                    "generated_tokens": generated_tokens,
                    "time_per_token_sec": gen_time / generated_tokens if generated_tokens > 0 else None,
                    "token_per_second": token_per_second,
                })

                print(
                    f"[KeywordEval Progress] {i}/{n_to_use} | correct={correct_count}",
                    flush=True,
                )

            total_qa_pairs = len(rows)
            fail_count = total_qa_pairs - correct_count
            accuracy = correct_count / total_qa_pairs if total_qa_pairs > 0 else 0.0
            correct_over_total = f"{correct_count}/{total_qa_pairs}"
            avg_token_per_second = (
                total_generated_tokens / total_generation_time
                if total_generation_time > 0 else 0.0
            )

            save_path = os.path.join(
                self.output_dir,
                f"keyword_eval_outputs_step_{step}.csv",
            )

            with open(save_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "question", "model_response", "ground_truth",
                    "keywords", "matched_keywords", "is_correct",
                    "generation_time_sec", "generated_tokens",
                    "time_per_token_sec", "token_per_second",
                    "keyword_correct", "keyword_fail", "keyword_total",
                    "keyword_correct_over_total", "keyword_accuracy",
                    "keyword_total_generation_time_sec",
                    "keyword_total_generated_tokens",
                    "keyword_avg_token_per_second",
                ])
                for r in rows:
                    writer.writerow([
                        r["question"],
                        r["model_response"],
                        r["ground_truth"],
                        json.dumps(r["keywords"], ensure_ascii=False),
                        json.dumps(r["matched_keywords"], ensure_ascii=False),
                        r["is_correct"],
                        r["generation_time_sec"],
                        r["generated_tokens"],
                        r["time_per_token_sec"],
                        r["token_per_second"],
                        correct_count,
                        fail_count,
                        total_qa_pairs,
                        correct_over_total,
                        accuracy,
                        total_generation_time,
                        total_generated_tokens,
                        avg_token_per_second,
                    ])

            print(f"[KeywordEval Saved] {save_path}", flush=True)
            print(
                f"[KeywordEval] correct/total={correct_over_total} accuracy={accuracy:.6f}",
                flush=True,
            )
            print(f"[KeywordEval] total_correct={correct_count}", flush=True)
            print(f"[KeywordEval] total_fail={fail_count}", flush=True)
            print(f"[KeywordEval] total_qa_pairs={total_qa_pairs}", flush=True)
            print(f"[KeywordEval] avg_token_per_second={avg_token_per_second:.6f}", flush=True)

            if self.csv is not None:
                row = {
                    "phase": self.phase,
                    "step": step,
                    "keyword_correct": correct_count,
                    "keyword_fail": fail_count,
                    "keyword_total": total_qa_pairs,
                    "keyword_correct_over_total": correct_over_total,
                    "keyword_accuracy": accuracy,
                    "keyword_total_generation_time_sec": total_generation_time,
                    "keyword_total_generated_tokens": total_generated_tokens,
                    "keyword_avg_token_per_second": avg_token_per_second,
                    "event": "keyword_eval",
                    "seq_mode": self.seq_mode,
                }
                if self.seq_len_used is not None:
                    row["seq_len_used"] = self.seq_len_used
                self.csv.write(row)

            return control

        finally:
            if was_training:
                model.train()
            self._running = False
