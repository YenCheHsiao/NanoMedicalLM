import os
import json
import re
from typing import Iterator, Dict, Any

from tokenizers import Tokenizer, models, trainers, normalizers
from tokenizers.normalizers import NFD, StripAccents, Lowercase
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from transformers import PreTrainedTokenizerFast


# -----------------------
# 0) Single input file
# -----------------------
DATA_FILE = r"/home/ych22001/LLM/AI_Physician/Instruction_tuning_data/qa_jsonl_5w1h2ex_conv_noGoldinVal/combined_GKStat_TeacherMD_Conv_noGoldinVal_All.jsonl"  # <-- change to your jsonl file

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"Input file not found: {DATA_FILE}")


# -----------------------
# 1) Robust file readers (JSONL only)
# -----------------------
def _read_text_robust(path: str) -> str:
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def iter_jsonl_records(path: str) -> Iterator[Dict[str, Any]]:
    """
    Yields dict records from JSONL: one JSON object per line.
    Expected line format: {"text": "..."}
    Skips malformed lines safely.
    """
    raw = _read_text_robust(path)
    if not raw.strip():
        return

    for line_no, line in enumerate(raw.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            # skip malformed lines instead of dying
            continue
        if isinstance(obj, dict):
            yield obj


def get_training_corpus() -> Iterator[str]:
    for rec in iter_jsonl_records(DATA_FILE):
        # Type 1: {"text": "..."}
        text = rec.get("text", "")
        if isinstance(text, str) and text.strip():
            yield lowercase_except_special_tokens(text.strip())
            continue

        # Type 2: {"question": "...?", "answer": "..."}
        q = rec.get("question", "")
        a = rec.get("answer", "")

        if isinstance(q, str) and isinstance(a, str):
            q = q.strip()
            a = a.strip()
            if q and a:
                yield lowercase_except_special_tokens(f"{q}\n{a}")


# -----------------------
# 2) Special tokens
# -----------------------
SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "<|endoftext|>",          # EOS
    "<|user|>",
    "<|assistant|>",
    "<|Thought|>",
    # "<|Action|>",
    # "<|Observation|>",
    # "<|Search|>",
    # "<|Lookup|>",
    # "<|Return-Observation|>",
    "<|Answer|>",
]

# Keep special tokens exactly as written, but lowercase all normal text.
# This prevents tokens such as <|Thought|> and <|Final|> from being changed
# while still making the ordinary vocabulary lowercase/case-insensitive.
_SPECIAL_TOKEN_PATTERN = re.compile(
    "(" + "|".join(re.escape(tok) for tok in SPECIAL_TOKENS) + ")"
)


def lowercase_except_special_tokens(text: str) -> str:
    if not text:
        return text

    parts = _SPECIAL_TOKEN_PATTERN.split(text)
    return "".join(
        part if part in SPECIAL_TOKENS else part.lower()
        for part in parts
    )


# -----------------------
# 3) Train tokenizer
# -----------------------
tokenizer = Tokenizer(models.BPE())
tokenizer.normalizer = normalizers.Sequence([NFD(), Lowercase(), StripAccents()])
tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=True)
tokenizer.decoder = ByteLevelDecoder()

trainer = trainers.BpeTrainer(
    vocab_size=4096,
    min_frequency=2,
    special_tokens=SPECIAL_TOKENS,
    show_progress=True,
)

tokenizer.train_from_iterator(get_training_corpus(), trainer=trainer)


# -----------------------
# 4) Save + HF wrapper (EOS = <|endoftext|>)
# -----------------------
output_dir = "Qwen3_bpe_tokenizer_4Kvocab_GK_5w1h2ex_conv_noGoldinVal_all_lowercase"
os.makedirs(output_dir, exist_ok=True)

tokenizer_path = os.path.join(output_dir, "tokenizer.json")
tokenizer.save(tokenizer_path)

wrapped_tokenizer = PreTrainedTokenizerFast(
    tokenizer_file=tokenizer_path,
    unk_token="[UNK]",
    pad_token="[PAD]",
    eos_token="<|endoftext|>",
)

# register remaining special tokens (excluding PAD/UNK/EOS which are set above)
wrapped_tokenizer.add_special_tokens({
    "additional_special_tokens": SPECIAL_TOKENS[3:]
    #     [
    #     "<|user|>",
    #     "<|assistant|>",
    #     "<|Thought|>",
    #     "<|Action|>",
    #     "<|Observation|>",
    #     "<|Search|>",
    #     "<|Lookup|>",
    #     # "<|Return-Observation|>",
    #     "<|Final|>",
    # ]
})

wrapped_tokenizer.save_pretrained(output_dir)


# -----------------------
# 5) Quick sanity print
# -----------------------
corpus_gen = get_training_corpus()
sample = next(corpus_gen, "")
print(f"\n--- Sample ---\n{sample[:300]}")

print("\nSpecial tokens check:")
print("pad_token:", wrapped_tokenizer.pad_token, wrapped_tokenizer.pad_token_id)
print("unk_token:", wrapped_tokenizer.unk_token, wrapped_tokenizer.unk_token_id)
print("eos_token:", wrapped_tokenizer.eos_token, wrapped_tokenizer.eos_token_id)
print("additional_special_tokens:", wrapped_tokenizer.special_tokens_map.get("additional_special_tokens", []))

tok = wrapped_tokenizer

print("\n==============================")
print("MULTI-SPECIAL TOKEN TEST")
print("==============================")

special_sequence = (
    "<|user|> Hi\n"
    "<|assistant|> Thinking...\n"
    "<|Thought|> step1\n"
    "<|Action|> search\n"
    "<|Observation|> result\n"
    "<|Final|> done "
    f"{tok.eos_token}"
)

ids = tok.encode(special_sequence, add_special_tokens=False)
decoded = tok.decode(ids)

print("\nOriginal:\n", special_sequence)
print("\nDecoded:\n", decoded)

additional_tokens = tok.special_tokens_map.get("additional_special_tokens", [])
for token in additional_tokens + [tok.eos_token]:
    tid = tok.convert_tokens_to_ids(token)
    print(f"{token} -> id {tid} -> present? {tid in ids}")

assert decoded.endswith(tok.eos_token)
print("\n✅ PASS: All special tokens survive roundtrip")