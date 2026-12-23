import os
import csv
import json
import re
import time
import argparse
import importlib
import torch
from datasets import Dataset, load_dataset, load_from_disk
from transformers import AutoTokenizer, AutoModelForCausalLM

USER_TAG = "<|user|>"
ASSISTANT_TAG = "<|assistant|>"
END_TAG = "<|endoftext|>"
THOUGHT_TAG = "<|Thought|>"
ANSWER_TAG = "<|Answer|>"


def build_hf_dataset_from_qa_jsonl(path):
    """
    Load the same QA JSONL format used by data_qa.py:
      {"question": "...", "answer": "..."}
    """
    rows = []

    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except Exception as e:
                print(
                    f"[WARN] Skipping malformed line {line_num} in {path}: {e}",
                    flush=True,
                )
                continue

            question = obj.get("question", None)
            answer = obj.get("answer", None)

            if not isinstance(question, str) or not isinstance(answer, str):
                continue

            question = question.strip()
            answer = answer.strip()

            if not question or not answer:
                continue

            rows.append({"question": question, "answer": answer})

    if not rows:
        raise ValueError(f"No valid QA rows found in: {path}")

    return Dataset.from_list(rows)


def maybe_format_cot_answer(answer):
    """Format direct and chain-of-thought answers as in data_qa.py."""
    if not isinstance(answer, str):
        return answer

    out = answer.strip()

    if THOUGHT_TAG in out and ANSWER_TAG in out:
        return out

    has_step = re.search(r"\bStep\s*\d+\s*:", out, flags=re.IGNORECASE) is not None
    has_final = re.search(r"\bFinal answer\s*:", out, flags=re.IGNORECASE) is not None

    if has_step and has_final:
        out = re.sub(
            r"\bFinal answer\s*:\s*",
            f"\n{ANSWER_TAG}\n",
            out,
            count=1,
            flags=re.IGNORECASE,
        )

        if THOUGHT_TAG not in out:
            out = f"{THOUGHT_TAG}\n{out}"

        return out

    return f"{THOUGHT_TAG}\n{ANSWER_TAG}\n{out}"


def format_qa_text(question, answer):
    """Format one QA pair exactly as in data_qa.py."""
    answer = maybe_format_cot_answer(answer)
    prompt_text = f"{USER_TAG}\n{question}\n{ASSISTANT_TAG}\n"
    full_text = f"{prompt_text}{answer}\n{END_TAG}"
    return {"prompt_text": prompt_text, "full_text": full_text}


def get_text(example, keys):
    for k in keys:
        v = example.get(k, None)
        if v is not None:
            return str(v)
    return ""


def load_dataset_flexible(data_path):
    """
    Load QA data while using the same strict JSONL loader as data_qa.py.

    For a JSONL file, each valid line must contain non-empty string fields:
      {"question": "...", "answer": "..."}

    Other previously supported dataset formats remain available.
    """
    if os.path.isdir(data_path):
        try:
            ds = load_from_disk(data_path)
            if hasattr(ds, "keys"):
                split_name = list(ds.keys())[0]
                print(f"[Dataset] Using split: {split_name}", flush=True)
                return ds[split_name]
            return ds
        except Exception:
            ds = load_dataset(data_path)
            if hasattr(ds, "keys"):
                split_name = list(ds.keys())[0]
                print(f"[Dataset] Using split: {split_name}", flush=True)
                return ds[split_name]
            return ds
    else:
        if data_path.endswith(".jsonl"):
            return build_hf_dataset_from_qa_jsonl(data_path)
        elif data_path.endswith(".json"):
            return load_dataset("json", data_files=data_path)["train"]
        elif data_path.endswith(".csv"):
            return load_dataset("csv", data_files=data_path)["train"]
        else:
            raise ValueError(f"Unsupported data file: {data_path}")


def patch_custom_config_for_generate(model) -> None:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return

    if not hasattr(cfg, "num_hidden_layers"):
        if hasattr(cfg, "num_layers"):
            cfg.num_hidden_layers = int(getattr(cfg, "num_layers"))
        else:
            n = None
            try:
                n = len(model.model.layers)
            except Exception:
                pass
            cfg.num_hidden_layers = int(n) if n is not None else 1

    if not hasattr(cfg, "hidden_size") and hasattr(cfg, "embed_dim"):
        cfg.hidden_size = int(getattr(cfg, "embed_dim"))

    if not hasattr(cfg, "num_attention_heads") and hasattr(cfg, "q_heads"):
        cfg.num_attention_heads = int(getattr(cfg, "q_heads"))

    cfg.use_cache = False

    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        gen_cfg.use_cache = False


def load_model_and_tokenizer(args, device):
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)

    if args.model_type == "hf":
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() and args.device is None else None,
            trust_remote_code=True,
        )

        if args.device is not None:
            model = model.to(device)

    elif args.model_type == "custom":
        try:
            custom_model_module = importlib.import_module(args.custom_model_module)
            CustomTransformerForCausalLM = getattr(
                custom_model_module,
                "CustomTransformerForCausalLM",
            )
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                f"Could not import custom model module: {args.custom_model_module!r}. "
                "Make sure the module is installed or its .py file is in the current "
                "directory or PYTHONPATH."
            ) from e
        except AttributeError as e:
            raise AttributeError(
                f"Module {args.custom_model_module!r} does not define "
                "CustomTransformerForCausalLM."
            ) from e

        print(
            f"[Model] Imported CustomTransformerForCausalLM from "
            f"{args.custom_model_module}",
            flush=True,
        )

        CustomTransformerForCausalLM.all_tied_weights_keys = {}
        CustomTransformerForCausalLM.tie_weights = lambda self, *args, **kwargs: None

        model = CustomTransformerForCausalLM.from_pretrained(args.model_path)
        patch_custom_config_for_generate(model)

        if torch.cuda.is_available() and device.startswith("cuda"):
            model = model.to(device)
        else:
            model = model.to(device)
    else:
        raise ValueError(f"Unsupported model_type: {args.model_type}")

    model.eval()

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


@torch.no_grad()
def generate_one(model, tokenizer, prompt, device, max_new_tokens):
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
    )

    if "token_type_ids" in inputs:
        inputs.pop("token_type_ids")

    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    input_len = inputs["input_ids"].shape[1]
    
    start_time = time.time()
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id,
        use_cache=False,
    )
    gen_time = time.time() - start_time
    
    output_len = outputs[0].shape[0]
    generated_tokens = max(0, output_len - input_len)

    generated_ids = outputs[0][input_len:]
    # Keep special tokens such as <|Thought|>, <|Answer|>, and <|endoftext|>.
    text = tokenizer.decode(
        generated_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )

    # if "<|assistant|>" in text:
    #     response = text.split("<|assistant|>")[-1].strip()
    # else:
    #     response = text.strip()
    response = text.strip()

    return response, gen_time, generated_tokens


def main():
    parser = argparse.ArgumentParser(description="Generate outputs from model and save as CSV or JSON")

    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--model_type", type=str, choices=["hf", "custom"], default="hf")
    parser.add_argument(
        "--custom_model_module",
        type=str,
        default="save_Model_2Kvocab_tying_dropout",
        help=(
            "Python module containing CustomTransformerForCausalLM. "
            "Do not include the .py extension. Used only when --model_type custom."
        ),
    )

    parser.add_argument("--data_path", type=str, required=True)

    parser.add_argument("--output_name", type=str, required=True,
                        help="Output filename, e.g. outputs.csv or outputs.json")
    parser.add_argument("--format", type=str, choices=["csv", "json"], default="csv")

    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument(
        "--start_index",
        type=int,
        default=1,
        help="1-based index of the first example to evaluate (inclusive).",
    )
    parser.add_argument(
        "--end_index",
        type=int,
        default=None,
        help="1-based index of the last example to evaluate (inclusive). Default: last example.",
    )
    parser.add_argument("--device", type=str, default=None)

    args = parser.parse_args()

    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using device: {device}", flush=True)
    print(f"[Device] CUDA available: {torch.cuda.is_available()}", flush=True)

    model, tokenizer = load_model_and_tokenizer(args, device)
    dataset = load_dataset_flexible(args.data_path)

    # Keep the original dataset order; no shuffling is performed.
    total_val = len(dataset)

    start_index = max(1, int(args.start_index))
    end_index = total_val if args.end_index is None else int(args.end_index)
    end_index = min(end_index, total_val)

    if start_index > total_val:
        raise ValueError(
            f"start_index={start_index} exceeds the dataset size ({total_val})."
        )
    if end_index < start_index:
        raise ValueError(
            f"end_index={end_index} must be greater than or equal to "
            f"start_index={start_index}."
        )

    # Convert the user-facing 1-based inclusive range to Python's
    # 0-based, end-exclusive range.
    selected_indices = range(start_index - 1, end_index)
    n_to_use = end_index - start_index + 1

    print(
        f"[SaveOutputs] using indices {start_index}-{end_index} "
        f"({n_to_use}/{total_val} examples)",
        flush=True,
    )

    data_iter = (
        dataset.select(selected_indices)
        if hasattr(dataset, "select")
        else dataset[start_index - 1:end_index]
    )

    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_name = os.path.basename(
        os.path.dirname(
            os.path.dirname(os.path.normpath(args.model_path))
        )
    )
    output_dir = os.path.join(script_dir, model_name)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, args.output_name)

    rows = []
    total_generation_time = 0.0
    total_generated_tokens = 0

    for i, ex in enumerate(data_iter, start_index):
        question = get_text(ex, ["question", "input", "prompt"]).strip()
        answer = get_text(ex, ["answer", "output", "label"]).strip()

        if not question or not answer:
            print(f"[WARN] Skipping example {i}: empty question or answer", flush=True)
            continue

        # Use exactly the same QA prompt formatting as data_qa.py, and
        # format the reference answer as either direct QA or CoT QA with
        # <|Thought|>, <|Answer|>, and <|endoftext|> retained.
        formatted = format_qa_text(question, answer)
        prompt = formatted["prompt_text"]
        ground_truth = formatted["full_text"][len(prompt):]

        response, gen_time, generated_tokens = generate_one(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            max_new_tokens=args.max_new_tokens,
        )
        
        total_generation_time += gen_time
        total_generated_tokens += generated_tokens

        rows.append({
            "question": question,
            "model_response": response,
            "ground_truth": ground_truth,
            "generation_time_sec": gen_time,
            "generated_tokens": generated_tokens,
            "time_per_token_sec": gen_time / generated_tokens if generated_tokens > 0 else None,
        })
        print(
            f"[Progress] dataset index {i} "
            f"({i - start_index + 1}/{n_to_use})",
            flush=True,
        )

    if args.format == "csv":
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "question", "model_response", "ground_truth",
                "generation_time_sec", "generated_tokens", "time_per_token_sec"
            ])
            for r in rows:
                writer.writerow([
                    r["question"], r["model_response"], r["ground_truth"],
                    r["generation_time_sec"], r["generated_tokens"], r["time_per_token_sec"]
                ])
    else:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, ensure_ascii=False)

    avg_time_per_sample = total_generation_time / len(rows) if len(rows) > 0 else 0.0
    avg_time_per_token = total_generation_time / total_generated_tokens if total_generated_tokens > 0 else 0.0

    print(f"[Saved] {output_path}", flush=True)
    print(f"[Timing] total_generation_time_sec={total_generation_time:.6f}", flush=True)
    print(f"[Timing] avg_generation_time_per_sample_sec={avg_time_per_sample:.6f}", flush=True)
    print(f"[Timing] total_generated_tokens={total_generated_tokens}", flush=True)
    print(f"[Timing] avg_generation_time_per_token_sec={avg_time_per_token:.6f}", flush=True)


if __name__ == "__main__":
    main()