#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import re
from typing import Dict, Any, Optional, List

from datasets import Dataset
from transformers import PreTrainedTokenizerBase


USER_TAG = "<|user|>"
ASSISTANT_TAG = "<|assistant|>"
END_TAG = "<|endoftext|>"
THOUGHT_TAG = "<|Thought|>"
ANSWER_TAG = "<|Answer|>"


# ============================================================
# Dataset loading
# ============================================================

def build_hf_dataset_from_qa_jsonl(path: str) -> Dataset:
    """
    Load a JSONL file where each line is:
      {"question": "...", "answer": "..."}
    Returns a HuggingFace Dataset with columns: question, answer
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
                print(f"[WARN] Skipping malformed line {line_num} in {path}: {e}", flush=True)
                continue

            q = obj.get("question", None)
            a = obj.get("answer", None)

            if not isinstance(q, str) or not isinstance(a, str):
                continue

            q = q.strip()
            a = a.strip()

            if not q or not a:
                continue

            rows.append({
                "question": q,
                "answer": a,
            })

    if not rows:
        raise ValueError(f"No valid QA rows found in: {path}")

    return Dataset.from_list(rows)


def _normalize_messages(raw_messages: Any) -> List[Dict[str, str]]:
    """
    Normalize a messages field into a clean list of:
      {"role": "user"|"assistant", "content": "..."}

    Invalid roles and empty content are skipped.
    """
    if not isinstance(raw_messages, list):
        return []

    messages = []
    for msg in raw_messages:
        if not isinstance(msg, dict):
            continue

        role = str(msg.get("role", "")).strip().lower()
        content = msg.get("content", "")
        if content is None:
            continue
        content = str(content).strip()

        if role not in {"user", "assistant"}:
            continue
        if not content:
            continue

        messages.append({"role": role, "content": content})

    return messages


def build_hf_dataset_from_mixed_jsonl(path: str) -> Dataset:
    """
    Load a JSONL file where each line is one of:
      {"text": "..."}
      {"question": "...", "answer": "..."}
      {"messages": [{"role": "user", "content": "..."}, ...]}

    Returns a HuggingFace Dataset with consistent columns:
      mode, text, question, answer

    where:
      mode == "text"          -> text contains plain LM text
      mode == "qa"            -> question/answer contain one QA pair
      mode == "conversation"  -> text contains JSON-serialized messages

    Conversation examples are stored as JSON text instead of a nested list so
    Dataset.from_list has simple, consistent column types across mixed rows.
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
                print(f"[WARN] Skipping malformed line {line_num} in {path}: {e}", flush=True)
                continue

            # Case 1: multi-turn conversation
            raw_messages = obj.get("messages", None)
            messages = _normalize_messages(raw_messages)
            if messages:
                has_user = any(m["role"] == "user" for m in messages)
                has_assistant = any(m["role"] == "assistant" for m in messages)
                if has_user and has_assistant:
                    rows.append({
                        "mode": "conversation",
                        "text": json.dumps(messages, ensure_ascii=False),
                        "question": "",
                        "answer": "",
                    })
                    continue

            # Case 2: plain pretraining text
            txt = obj.get("text", None)
            if isinstance(txt, str):
                txt = txt.strip()
                if txt:
                    rows.append({
                        "mode": "text",
                        "text": txt,
                        "question": "",
                        "answer": "",
                    })
                    continue

            # Case 3: QA pair
            q = obj.get("question", None)
            a = obj.get("answer", None)
            if isinstance(q, str) and isinstance(a, str):
                q = q.strip()
                a = a.strip()
                if q and a:
                    rows.append({
                        "mode": "qa",
                        "text": "",
                        "question": q,
                        "answer": a,
                    })
                    continue

            print(
                f"[WARN] Skipping line {line_num} in {path}: "
                f"must contain either {{'text': ...}}, "
                f"{{'question': ..., 'answer': ...}}, or "
                f"{{'messages': [{{'role': ..., 'content': ...}}, ...]}}",
                flush=True,
            )

    if not rows:
        raise ValueError(f"No valid rows found in: {path}")

    return Dataset.from_list(rows)


# ============================================================
# Shared padding / truncation
# ============================================================

def _finish_tokenized_example(
    input_ids: List[int],
    labels: List[int],
    tokenizer: PreTrainedTokenizerBase,
    seq_len: Optional[int],
    dynamic_unpadded: bool,
) -> Dict[str, Any]:
    """
    Apply optional fixed-length truncation/padding.
    Padding labels are always -100.
    """
    if len(input_ids) != len(labels):
        raise ValueError(
            f"input_ids and labels length mismatch: {len(input_ids)} vs {len(labels)}"
        )

    if dynamic_unpadded:
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": [1] * len(input_ids),
        }

    if seq_len is None:
        raise ValueError("seq_len must not be None when dynamic_unpadded=False")

    input_ids = input_ids[:seq_len]
    labels = labels[:seq_len]
    attention_mask = [1] * len(input_ids)

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("Tokenizer pad_token_id is None. Set tokenizer.pad_token first.")

    pad_needed = seq_len - len(input_ids)
    if pad_needed > 0:
        input_ids = input_ids + [pad_id] * pad_needed
        attention_mask = attention_mask + [0] * pad_needed
        labels = labels + [-100] * pad_needed

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


# ============================================================
# QA tokenization
# ============================================================

def maybe_format_cot_answer(answer: str) -> str:
    """
    Format both Direct QA and CoT QA answers.

    Direct QA:
      <|Thought|>
      <|Answer|>
      [Answer]

    CoT QA:
      <|Thought|>
      Step 1: ...
      <|Answer|>
      [Answer]
    """
    if not isinstance(answer, str):
        return answer

    out = answer.strip()

    # Avoid processing an answer that already contains both tags.
    if THOUGHT_TAG in out and ANSWER_TAG in out:
        return out

    has_step = (
        re.search(r"\bStep\s*\d+\s*:", out, flags=re.IGNORECASE)
        is not None
    )
    has_final = (
        re.search(r"\bFinal answer\s*:", out, flags=re.IGNORECASE)
        is not None
    )

    # CoT QA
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

    # Direct QA
    return f"{THOUGHT_TAG}\n{ANSWER_TAG}\n{out}"

def format_qa_text(question: str, answer: str) -> Dict[str, str]:
    """
    Format one QA pair as:

    <|user|>
    [Question]
    <|assistant|>
    [Answer]
    <|endoftext|>

    Returns both:
      - prompt_text : the part to mask in labels
      - full_text   : the full training sequence
    """
    answer = maybe_format_cot_answer(answer)

    prompt_text = f"{USER_TAG}\n{question}\n{ASSISTANT_TAG}\n"
    full_text = f"{prompt_text}{answer}\n{END_TAG}"
    return {
        "prompt_text": prompt_text,
        "full_text": full_text,
    }


def _tokenize_single_qa(
    example: Dict[str, str],
    tokenizer: PreTrainedTokenizerBase,
    seq_len: Optional[int],
    dynamic_unpadded: bool = False,
) -> Dict[str, Any]:
    """
    Tokenize one QA example and mask prompt/question tokens in labels.

    Labels:
      - prompt side => -100
      - answer side => normal labels
      - <|endoftext|> => normal labels, so the model learns to stop
      - padding => -100
    """
    formatted = format_qa_text(example["question"], example["answer"])
    prompt_text = formatted["prompt_text"]
    full_text = formatted["full_text"]

    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

    prompt_len = len(prompt_ids)

    labels = full_ids.copy()
    for i in range(min(prompt_len, len(labels))):
        labels[i] = -100

    return _finish_tokenized_example(
        input_ids=full_ids,
        labels=labels,
        tokenizer=tokenizer,
        seq_len=seq_len,
        dynamic_unpadded=dynamic_unpadded,
    )


# ============================================================
# Text tokenization
# ============================================================

def _tokenize_single_text(
    example: Dict[str, str],
    tokenizer: PreTrainedTokenizerBase,
    seq_len: Optional[int],
    dynamic_unpadded: bool = False,
) -> Dict[str, Any]:
    """
    Tokenize one plain text example for causal LM training.

    Labels:
      - all real tokens => normal labels
      - appended <|endoftext|> => normal labels
      - padding => -100
    """
    text = example["text"]

    # Append END_TAG if not already present. It remains unmasked in labels.
    if END_TAG and not text.endswith(END_TAG):
        text = f"{text}\n{END_TAG}"

    ids = tokenizer.encode(text, add_special_tokens=False)
    labels = ids.copy()

    return _finish_tokenized_example(
        input_ids=ids,
        labels=labels,
        tokenizer=tokenizer,
        seq_len=seq_len,
        dynamic_unpadded=dynamic_unpadded,
    )


# ============================================================
# Conversation tokenization
# ============================================================

def _tokenize_single_conversation(
    example: Dict[str, str],
    tokenizer: PreTrainedTokenizerBase,
    seq_len: Optional[int],
    dynamic_unpadded: bool = False,
) -> Dict[str, Any]:
    """
    Tokenize one multi-turn conversation.

    Expected example:
      mode = "conversation"
      text = JSON string of messages:
        [
          {"role": "user", "content": "..."},
          {"role": "assistant", "content": "..."},
          ...
        ]

    Formatting:
      <|user|>
      user text
      <|assistant|>
      assistant text
      <|endoftext|>
      <|user|>
      next user text
      <|assistant|>
      next assistant text
      <|endoftext|>

    Labels:
      - user turns => -100
      - role tags => -100
      - assistant content => normal labels
      - <|endoftext|> after every assistant response => normal labels
      - padding => -100

    Training <|endoftext|> after every assistant response teaches the model to
    stop after it finishes an assistant answer.
    """
    try:
        raw_messages = json.loads(example.get("text", "[]"))
    except Exception:
        raw_messages = []

    messages = _normalize_messages(raw_messages)
    if not messages:
        # Return a single ignored END token rather than crashing inside ds.map.
        ids = tokenizer.encode(END_TAG, add_special_tokens=False)
        labels = [-100] * len(ids)
        return _finish_tokenized_example(
            input_ids=ids,
            labels=labels,
            tokenizer=tokenizer,
            seq_len=seq_len,
            dynamic_unpadded=dynamic_unpadded,
        )

    input_ids: List[int] = []
    labels: List[int] = []

    for msg in messages:
        role = msg["role"]
        content = msg["content"]

        if role == "user":
            text = f"{USER_TAG}\n{content}\n"
            ids = tokenizer.encode(text, add_special_tokens=False)
            input_ids.extend(ids)
            labels.extend([-100] * len(ids))

        elif role == "assistant":
            # The assistant tag is prompt/context, so it is masked.
            tag_text = f"{ASSISTANT_TAG}\n"
            tag_ids = tokenizer.encode(tag_text, add_special_tokens=False)
            input_ids.extend(tag_ids)
            labels.extend([-100] * len(tag_ids))

            # Assistant content is the supervised target.
            answer_text = f"{content}\n"
            answer_ids = tokenizer.encode(answer_text, add_special_tokens=False)
            input_ids.extend(answer_ids)
            labels.extend(answer_ids)

            # IMPORTANT: train the model to generate <|endoftext|> after each
            # assistant response, so inference can stop cleanly.
            end_ids = tokenizer.encode(END_TAG, add_special_tokens=False)
            input_ids.extend(end_ids)
            labels.extend(end_ids)

            # Add a newline as masked context before a possible next user turn.
            # This keeps the raw text readable without asking the model to
            # predict the separator after END_TAG.
            newline_ids = tokenizer.encode("\n", add_special_tokens=False)
            input_ids.extend(newline_ids)
            labels.extend([-100] * len(newline_ids))

    return _finish_tokenized_example(
        input_ids=input_ids,
        labels=labels,
        tokenizer=tokenizer,
        seq_len=seq_len,
        dynamic_unpadded=dynamic_unpadded,
    )


# ============================================================
# Public tokenization helpers
# ============================================================

def tokenize_fixed_length_qa_masked(ds, tokenizer, seq_len: int, desc: str = "Tokenize QA fixed"):
    """
    Fixed-length tokenization for QA masked fine-tuning.
    """
    return ds.map(
        lambda ex: _tokenize_single_qa(
            ex,
            tokenizer=tokenizer,
            seq_len=seq_len,
            dynamic_unpadded=False,
        ),
        remove_columns=ds.column_names,
        desc=desc,
    )


def tokenize_dynamic_unpadded_qa_masked(ds, tokenizer, max_seq_len: int, desc: str = "Tokenize QA dynamic"):
    """
    Dynamic/unpadded tokenization for QA masked fine-tuning.
    Examples longer than max_seq_len are truncated.
    """
    def fn(ex):
        out = _tokenize_single_qa(
            ex,
            tokenizer=tokenizer,
            seq_len=None,
            dynamic_unpadded=True,
        )

        if len(out["input_ids"]) > max_seq_len:
            out["input_ids"] = out["input_ids"][:max_seq_len]
            out["labels"] = out["labels"][:max_seq_len]
            out["attention_mask"] = out["attention_mask"][:max_seq_len]

        return out

    return ds.map(
        fn,
        remove_columns=ds.column_names,
        desc=desc,
    )


def tokenize_fixed_length_mixed_masked(
    ds,
    tokenizer,
    seq_len: int,
    desc: str = "Tokenize mixed fixed",
):
    """
    Fixed-length tokenization for mixed data:
      - mode == 'qa'            -> masked QA processing
      - mode == 'text'          -> plain causal LM text processing
      - mode == 'conversation'  -> masked multi-turn assistant training
    """
    def fn(ex):
        if ex["mode"] == "qa":
            return _tokenize_single_qa(
                ex,
                tokenizer=tokenizer,
                seq_len=seq_len,
                dynamic_unpadded=False,
            )
        elif ex["mode"] == "text":
            return _tokenize_single_text(
                ex,
                tokenizer=tokenizer,
                seq_len=seq_len,
                dynamic_unpadded=False,
            )
        elif ex["mode"] == "conversation":
            return _tokenize_single_conversation(
                ex,
                tokenizer=tokenizer,
                seq_len=seq_len,
                dynamic_unpadded=False,
            )
        else:
            raise ValueError(f"Unknown mode: {ex['mode']}")

    return ds.map(
        fn,
        remove_columns=ds.column_names,
        desc=desc,
    )


def tokenize_dynamic_unpadded_mixed_masked(
    ds,
    tokenizer,
    max_seq_len: int,
    desc: str = "Tokenize mixed dynamic",
):
    """
    Dynamic/unpadded tokenization for mixed data:
      - mode == 'qa'            -> masked QA processing
      - mode == 'text'          -> plain causal LM text processing
      - mode == 'conversation'  -> masked multi-turn assistant training

    Examples longer than max_seq_len are truncated.
    """
    def fn(ex):
        if ex["mode"] == "qa":
            out = _tokenize_single_qa(
                ex,
                tokenizer=tokenizer,
                seq_len=None,
                dynamic_unpadded=True,
            )
        elif ex["mode"] == "text":
            out = _tokenize_single_text(
                ex,
                tokenizer=tokenizer,
                seq_len=None,
                dynamic_unpadded=True,
            )
        elif ex["mode"] == "conversation":
            out = _tokenize_single_conversation(
                ex,
                tokenizer=tokenizer,
                seq_len=None,
                dynamic_unpadded=True,
            )
        else:
            raise ValueError(f"Unknown mode: {ex['mode']}")

        if len(out["input_ids"]) > max_seq_len:
            out["input_ids"] = out["input_ids"][:max_seq_len]
            out["labels"] = out["labels"][:max_seq_len]
            out["attention_mask"] = out["attention_mask"][:max_seq_len]

        return out

    return ds.map(
        fn,
        remove_columns=ds.column_names,
        desc=desc,
    )
