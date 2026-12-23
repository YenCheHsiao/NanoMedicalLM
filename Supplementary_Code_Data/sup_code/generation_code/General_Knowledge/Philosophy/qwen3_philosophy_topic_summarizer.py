#!/usr/bin/env python3
import json
import re
import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# -----------------------
# Paths
# -----------------------
INPUT_JSON = Path("philosophy_index_allocated.json")
OUTPUT_JSON = Path("philosophy_topic_summaries.json")

MODEL_NAME = "Qwen/Qwen3-14B"

# -----------------------
# Generation parameters
# -----------------------
TEMPERATURE = 0.6
TOP_P = 0.95
TOP_K = 20
MIN_P = 0.0  # requested; if not supported by your transformers, keep disabled.
MAX_NEW_TOKENS = 38912  # enough for 100-200 word paragraph; increase if needed

# Qwen3 thinking delimiter token id (from your example)
THINK_END_TOKEN_ID = 151668  # </think>

PROMPT_TEMPLATE_WITH_SECTION  = (
    "You are a professor teaching philosophy to college students.\n"
    "Write one paragraph of approximately 100 to 200 words in plain ASCII that explains and summarizes "
    "<item-name> from Chapter <chapter-name>, Section <section-name>, highlighting its philosophical "
    "significance and relevance in a clear educational style."
)

PROMPT_TEMPLATE_CHAPTER_ONLY = (
    "You are a professor teaching philosophy to college students.\n"
    "Write one paragraph of approximately 100 to 200 words in plain ASCII that explains and summarizes "
    "<item-name> from Chapter <chapter-name>, highlighting its philosophical "
    "significance and relevance in a clear educational style."
)

# -----------------------
# Utilities
# -----------------------
def to_plain_ascii(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = s.encode("ascii", "ignore").decode("ascii", "ignore")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def build_prompt(item: str, chapter_name: str, section_name: Optional[str]) -> str:
    if section_name is not None and str(section_name).strip():
        return (PROMPT_TEMPLATE_WITH_SECTION
                .replace("<item-name>", item)
                .replace("<chapter-name>", chapter_name)
                .replace("<section-name>", str(section_name)))
    else:
        return (PROMPT_TEMPLATE_CHAPTER_ONLY
                .replace("<item-name>", item)
                .replace("<chapter-name>", chapter_name))


def load_json_list(path: Path) -> List[Dict[str, Any]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, list):
        raise ValueError(f"{path} must contain a JSON list.")
    return obj

def load_existing_output(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, list) else []
    except Exception:
        return []

def split_thinking_and_content(tokenizer, output_ids: List[int]) -> Dict[str, str]:
    """
    Follow the exact method you provided:
    - find last occurrence of </think> token id (151668)
    - everything before is thinking, after is final content
    """
    try:
        index = len(output_ids) - output_ids[::-1].index(THINK_END_TOKEN_ID)
    except ValueError:
        index = 0

    thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
    content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
    return {
        "thinking": thinking_content,
        "content": content
    }

# -----------------------
# Main
# -----------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--start-index", type=int, default=None,
        help="Start processing from this input index. If omitted, auto-resume from existing output length."
    )
    parser.add_argument(
        "--force-start-index", action="store_true",
        help="Use --start-index even if output exists (override auto-resume)."
    )
    parser.add_argument(
        "--enable-thinking", action="store_true",
        help="Enable thinking mode in apply_chat_template (default: off)."
    )
    args = parser.parse_args()

    rows = load_json_list(INPUT_JSON)
    outputs = load_existing_output(OUTPUT_JSON)

    # Resume logic:
    if args.start_index is None:
        start_idx = len(outputs)
        mode = "auto-resume"
    else:
        if OUTPUT_JSON.exists() and not args.force_start_index:
            start_idx = len(outputs)
            mode = "auto-resume (output exists; use --force-start-index to override)"
        else:
            start_idx = max(0, args.start_index)
            mode = "manual start-index"

    start_idx = min(start_idx, len(rows))

    print(f"Input items: {len(rows)}")
    print(f"Existing outputs: {len(outputs)}")
    print(f"Start index: {start_idx} ({mode})")
    print(f"Thinking mode: {'ON' if args.enable_thinking else 'OFF'}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype="auto",
        device_map="auto"
    )
    model.eval()

    for idx in range(start_idx, len(rows)):
        row = rows[idx]
        item = str(row.get("item", "")).strip()
        if not item:
            continue

        chapter_name = row.get("chapter_title") or f"Chapter {row.get('chapter', 'Unknown')}"
        section_name = row.get("section")  # keep None if missing

        # enforce ASCII in prompt parts
        item_ascii = to_plain_ascii(item)
        chapter_ascii = to_plain_ascii(str(chapter_name))
        section_ascii = to_plain_ascii(str(section_name)) if section_name is not None else None

        prompt = build_prompt(item_ascii, chapter_ascii, section_ascii)

        # ---- follow your exact extraction method ----
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=args.enable_thinking
        )
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

        gen_kwargs = dict(
            **model_inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            top_k=TOP_K,
        )

        # min_p support varies by transformers version; since you want 0, it's safe to omit.
        # If your version supports it, you can uncomment:
        # gen_kwargs["min_p"] = MIN_P

        with torch.no_grad():
            generated_ids = model.generate(**gen_kwargs)

        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

        parsed = split_thinking_and_content(tokenizer, output_ids)
        content = parsed["content"]

        # Keep only final content as context, in ASCII
        content_ascii = to_plain_ascii(content)

        outputs.append({
            "chapter": chapter_ascii,
            "section": section_ascii,
            "topic": item_ascii,
            "context": content_ascii
        })

        # Save frequently
        if (idx + 1) % 5 == 0:
            OUTPUT_JSON.write_text(json.dumps(outputs, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[{idx+1}/{len(rows)}] saved progress")

    OUTPUT_JSON.write_text(json.dumps(outputs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n✅ Done. Wrote {len(outputs)} entries to {OUTPUT_JSON}")

if __name__ == "__main__":
    main()
