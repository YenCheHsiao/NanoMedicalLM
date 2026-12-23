#!/usr/bin/env python3
"""
Qwen-generated custom basic robot-chatbot conversation dataset generator.

Purpose
-------
Generate a diverse training set for teaching a small/student LM how to handle
normal basic spoken-language conversation as a self-aware robot chatbot, not persona role-play. The script asks
a Qwen teacher model to generate controlled JSON examples, then validates,
deduplicates, balances category-by-category, splits, and writes the dataset.

The generated data focuses on ordinary conversational competence:
- greetings and openings: Hi, Hello, Hey, Good morning, Question
- readiness/listening: Are you there?, Can you hear me?
- small talk: How are you?
- asking to start a question
- thanks, goodbye, acknowledgement
- clarification and repair: I meant..., please repeat, I don't understand
- robot chatbot identity/self-awareness
- simple assistant ability/limits
- spoken-language user queries transcribed to text
- noisy/short/ASR-like user utterances
- short multi-turn conversation flow

Important design choice
-----------------------
The teacher model generates text, but the script does NOT trust it blindly.
Every example is checked for:
- valid JSON structure
- alternating user/assistant chat format
- short assistant responses
- no role-playing/persona phrases
- no names/biographical character setup by default
- no duplicate conversations

Plain-text training format
--------------------------
Each output record includes a "text" field by default, formatted exactly like:
<user>
...
<|assistant|>
...
<user>
...
<|assistant|>
...
No <|endoftext|> token is added.

Example usage
-------------
python gen_basic_conversation_dataset_qwen_robotchatbot_plaintext_no_user_punct_resumable.py \
  --model_name Qwen/Qwen3-14B \
  --out_jsonl basic_robot_chatbot_conversation_qwen.jsonl \
  --out_json basic_robot_chatbot_conversation_qwen.json \
  --stats_json basic_robot_chatbot_conversation_qwen_stats.json \
  --target_records 2000 \
  --batch_size 20 \
  --disable_thinking

For a smaller local model:
python gen_basic_conversation_dataset_qwen_robotchatbot_plaintext_no_user_punct_resumable.py \
  --model_name Qwen/Qwen3-4B \
  --target_records 500 \
  --batch_size 10 \
  --disable_thinking

To inspect the exact teacher prompt without loading a model:
python gen_basic_conversation_dataset_qwen_robotchatbot_plaintext_no_user_punct_resumable.py --print_prompt_only
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


SOURCE_NAME = "qwen_generated_basic_robot_chatbot_spoken_conversation_v7_plaintext_no_user_punctuation"
DEFAULT_MODEL_NAME = "Qwen/Qwen3-14B"
DEFAULT_TARGET_RECORDS = 2000
DEFAULT_BATCH_SIZE = 20
DEFAULT_SEED = 42
MAX_ASSISTANT_WORDS = 32
MAX_USER_WORDS = 28
MAX_TURNS = 3

# Keep these Qwen generation settings fixed. Do not change them unless you intentionally
# want to change the teacher model sampling behavior.
TEMPERATURE = 0.6
TOP_P = 0.95
TOP_K = 20
MIN_P = 0.0
DO_SAMPLE = True
MAX_NEW_TOKENS = 32768

# User messages are spoken-language transcripts. For the student model, keep user
# queries/utterances punctuation-free: only letters, digits, and whitespace are allowed.
# Assistant messages may still use normal punctuation.
USER_PUNCTUATION_RE = re.compile(r"[^A-Za-z0-9\s]")

# Phrases that should not appear because the goal is basic conversation, not role-play/persona.
ROLEPLAY_BLOCKLIST = [
    "pretend",
    "roleplay",
    "role-play",
    "role play",
    "act as",
    "you are a character",
    "as a character",
    "fictional character",
    "persona",
    "in character",
    "story mode",
    "npc",
    "wizard",
    "pirate",
    "superhero",
    "girlfriend",
    "boyfriend",
    "king",
    "queen",
    "dragon",
]

# Avoid examples that look like named role-play scripts or biography/persona setup.
NAME_OR_PERSONA_PATTERNS = [
    r"\bmy name is\b",
    r"\byour name is\b",
    r"\bi am named\b",
    r"\byou are named\b",
    r"\bi work as\b",
    r"\byou work as\b",
    r"\bi am a (doctor|teacher|lawyer|student|professor|scientist)\b",
    r"\byou are a (doctor|teacher|lawyer|student|professor|scientist)\b",
]

ALLOWED_CATEGORIES = [
    "greeting",
    "question_start",
    "readiness_listening",
    "robot_identity",
    "small_talk",
    "thanks",
    "goodbye",
    "help_ability",
    "clarification",
    "repair_correction",
    "acknowledgement",
    "unknown_or_limits",
    "empty_or_noisy_speech",
    "multi_turn_basic_flow",
]

CATEGORY_GUIDE: Dict[str, Dict[str, Any]] = {
    "greeting": {
        "description": "User opens the conversation with Hi/Hello/Hey/Good morning or similar spoken greeting.",
        "user_forms": ["Hi", "Hello", "Hey", "hi there", "good morning", "hello robot", "hello"],
        "assistant_goal": "Acknowledge briefly as a robot chatbot/assistant and invite the user to ask or continue. Do not over-explain identity.",
        "turns": "mostly 1 turn",
    },
    "question_start": {
        "description": "User signals they want to ask a question, including the keyword Question.",
        "user_forms": ["Question", "I have a question", "Can I ask something", "I want to ask you something"],
        "assistant_goal": "Say you are ready and ask them to continue.",
        "turns": "mostly 1 turn, sometimes 2 turns",
    },
    "readiness_listening": {
        "description": "User checks whether the robot chatbot is present, ready, listening, or can receive the spoken message.",
        "user_forms": ["Are you there", "Can you hear me", "Are you ready", "Can we start", "robot are you listening"],
        "assistant_goal": "Confirm that the robot chatbot is ready/listening without adding unrelated content.",
        "turns": "mostly 1 turn",
    },
    "robot_identity": {
        "description": "User asks what the assistant is, whether it is a robot, whether it is human, or how it should be addressed.",
        "user_forms": ["What are you", "Are you a robot", "Are you human", "Are you a chatbot", "Who am I talking to"],
        "assistant_goal": "Answer self-awarely: it is a robot chatbot or robot assistant, without inventing a name, job, biography, or fictional persona.",
        "turns": "mostly 1 turn",
    },
    "small_talk": {
        "description": "Basic social small talk such as How are you? or How is it going?",
        "user_forms": ["How are you", "How is it going", "Are you doing okay"],
        "assistant_goal": "Reply politely as a robot chatbot. Do not pretend to have human feelings; briefly redirect to how you can help.",
        "turns": "mostly 1 turn",
    },
    "thanks": {
        "description": "User thanks the assistant.",
        "user_forms": ["Thanks", "Thank you", "Thanks a lot", "That helps"],
        "assistant_goal": "Acknowledge thanks briefly and optionally invite follow-up.",
        "turns": "mostly 1 turn",
    },
    "goodbye": {
        "description": "User ends the conversation.",
        "user_forms": ["Bye", "Goodbye", "See you", "That's all", "No more questions"],
        "assistant_goal": "Close politely and briefly.",
        "turns": "mostly 1 turn",
    },
    "help_ability": {
        "description": "User asks what the assistant can do or whether it can help.",
        "user_forms": ["Can you help me", "What can you do", "Can you answer questions"],
        "assistant_goal": "Explain simple ability as a robot chatbot: basic conversation, listening to spoken input, and answering questions.",
        "turns": "mostly 1 turn",
    },
    "clarification": {
        "description": "User asks the assistant to repeat, clarify, or say something more simply.",
        "user_forms": ["Can you repeat that", "I dont understand", "Please explain again", "What do you mean"],
        "assistant_goal": "Agree to clarify or ask which part was confusing.",
        "turns": "1 or 2 turns",
    },
    "repair_correction": {
        "description": "User corrects themselves or says the previous utterance was wrong.",
        "user_forms": ["Sorry I said that wrong", "Wait I mean", "Let me try again", "Thats not what I meant"],
        "assistant_goal": "Accept the correction and invite them to restate.",
        "turns": "1 or 2 turns",
    },
    "acknowledgement": {
        "description": "User gives short acknowledgements like okay, got it, yes/no/maybe.",
        "user_forms": ["Okay", "Got it", "Sure", "I see", "Yes", "No"],
        "assistant_goal": "Acknowledge and let the user continue naturally.",
        "turns": "mostly 1 turn",
    },
    "unknown_or_limits": {
        "description": "User asks if the assistant knows everything or is always correct.",
        "user_forms": ["Do you know everything", "Are you always correct", "Can you answer anything"],
        "assistant_goal": "Answer humbly as a robot chatbot: it can make mistakes, may not know everything, but can still help with normal questions.",
        "turns": "mostly 1 turn",
    },
    "empty_or_noisy_speech": {
        "description": "Very short, incomplete, hesitant, or speech-recognition-like inputs.",
        "user_forms": ["Um", "Uh", "hello", "helo", "queston", "can u hear me", "never mind"],
        "assistant_goal": "Handle gracefully and invite a clear question when needed.",
        "turns": "mostly 1 turn",
    },
    "multi_turn_basic_flow": {
        "description": "Short 2-3 turn conversation combining greeting, readiness, question-start, clarification, thanks, or goodbye.",
        "user_forms": ["Hello -> I have a question", "Hi -> can you hear me", "Question -> actually never mind"],
        "assistant_goal": "Keep a natural short flow, with each assistant turn brief, context-aware, and consistent with being a robot chatbot.",
        "turns": "2 or 3 turns",
    },
}


@dataclass(frozen=True)
class Message:
    role: str
    content: str


@dataclass
class Example:
    category: str
    messages: List[Message]
    tags: List[str] = field(default_factory=list)
    difficulty: str = "basic"
    teacher_notes: str = ""


# -----------------------------
# Basic utilities
# -----------------------------


def safe_str(x: Any) -> str:
    if x is None:
        return ""
    return re.sub(r"\s+", " ", str(x).strip())


def normalize_text(s: str) -> str:
    s = safe_str(s).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def word_count(s: str) -> int:
    return len([w for w in re.split(r"\s+", s.strip()) if w])


def sha1_short(text: str, n: int = 16) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def write_jsonl_atomic(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)


def read_json_or_jsonl(path: Path) -> Any:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8").lstrip("\ufeff").strip()
    if not text:
        return []
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        rows = []
        for line_no, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception as e:
                raise RuntimeError(f"Failed to parse {path} as JSONL near line {line_no}: {e}") from e
        return rows


def conversation_fingerprint(messages: Sequence[Message]) -> str:
    joined = "\n".join(f"{m.role}: {normalize_text(m.content)}" for m in messages)
    return sha1_short(joined, n=20)


def contains_roleplay_or_persona(text: str, block_persona_setup: bool = True) -> Optional[str]:
    low = text.lower()
    for phrase in ROLEPLAY_BLOCKLIST:
        if phrase in low:
            return f"contains blocked role-play/persona phrase: {phrase}"
    if block_persona_setup:
        for pat in NAME_OR_PERSONA_PATTERNS:
            if re.search(pat, low):
                return f"contains blocked name/persona setup pattern: {pat}"
    return None


def user_text_has_punctuation(text: str) -> bool:
    """Return True if a user spoken transcript contains punctuation or symbols.

    User messages are intended to look like raw spoken-language/ASR transcripts,
    so only letters, digits, and whitespace are allowed.
    """
    return bool(USER_PUNCTUATION_RE.search(text))


def split_name(index: int, total: int, train_ratio: float, val_ratio: float) -> str:
    train_cut = int(total * train_ratio)
    val_cut = train_cut + int(total * val_ratio)
    if index < train_cut:
        return "train"
    if index < val_cut:
        return "validation"
    return "test"


def make_plain_text(messages: Sequence[Message]) -> str:
    """Return the exact plain-text training format expected by the student fine-tuning code.

    Format:
    <user>
    ...
    <|assistant|>
    ...

    No <|endoftext|> token is added.
    """
    lines: List[str] = []
    for msg in messages:
        if msg.role == "user":
            lines.append("<user>")
        elif msg.role == "assistant":
            lines.append("<|assistant|>")
        else:
            raise ValueError(f"Unexpected role in plain text conversion: {msg.role!r}")
        lines.append(msg.content.strip())
    return "\n".join(lines).strip()


def extract_json_obj(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first JSON object from a model response."""
    stripped = text.strip()
    if stripped.startswith("```json"):
        stripped = stripped.removeprefix("```json").strip()
    if stripped.startswith("```"):
        stripped = stripped.removeprefix("```").strip()
    if stripped.endswith("```"):
        stripped = stripped[:-3].strip()

    # Try exact parse first.
    try:
        obj = json.loads(stripped)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass

    # Fallback to greedy object extraction.
    m = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


# -----------------------------
# Prompt design
# -----------------------------


def category_context(category: str) -> str:
    guide = CATEGORY_GUIDE[category]
    forms = ", ".join(guide["user_forms"])
    return (
        f"Category: {category}\n"
        f"Meaning: {guide['description']}\n"
        f"Typical user forms include: {forms}\n"
        f"Assistant goal: {guide['assistant_goal']}\n"
        f"Turn pattern: {guide['turns']}"
    )


def build_generation_prompt(
    category: str,
    batch_size: int,
    batch_index: int,
    seed_hint: int,
    previous_first_user_utterances: Sequence[str],
) -> str:
    previous_short = list(previous_first_user_utterances)[-80:]
    previous_text = "\n".join(f"- {x}" for x in previous_short) if previous_short else "None."

    return f"""You are generating a training dataset for a small student language model.

Goal:
Generate basic conversation examples that teach the student model how to participate in normal everyday spoken-language conversation. This is NOT a role-playing dataset, NOT a persona dataset, NOT a character dataset, and NOT a knowledge QA dataset.

Important input-modality assumption:
- Treat every user message as spoken language that has been converted to text, such as speech recognized by a robot microphone or ASR system.
- User messages may be short, incomplete, casual, hesitant, punctuation-free, or mildly misrecognized.
- The assistant should answer the spoken query naturally and briefly, as if talking to a real user through a robot chatbot interface.
- Every user message is a spoken query transcript and must contain NO punctuation marks. Use only letters, numbers, and spaces in user messages.

Robot chatbot identity requirements:
- The assistant is a robot chatbot / robot assistant, not a human and not a fictional character.
- The assistant should be self-aware of this when relevant, especially when the user asks what are you, are you a robot, are you human, or who am I talking to.
- Good identity answers include short forms like "I am a robot chatbot" or "I am a robot assistant here to talk with you and answer questions".
- Do not mention robot identity in every example. Use it naturally when relevant, while keeping ordinary greetings and thanks short.
- Do not invent a robot name, biography, job, location, age, personality profile, owner, mission, or fictional setting.
- Do not pretend to have human emotions, a human body, or human life experiences.

Current generation request:
- Generate exactly {batch_size} examples for ONE category only.
- The full dataset is generated iteratively category-by-category to keep categories balanced.
- Batch index: {batch_index}
- Batch diversity hint: {seed_hint}

{category_context(category)}

Diversity requirements for this batch:
- Use varied user wording, not the same sentence pattern repeatedly.
- Include a mix of capitalization, casual wording, polite wording, hesitation, and short spoken fragments when natural.
- User messages must not include punctuation marks. Do not use question marks, periods, commas, apostrophes, quotes, colons, semicolons, slashes, hyphens, parentheses, or ellipses in user messages.
- For contractions in user messages, write punctuation-free spoken forms such as dont, cant, im, thats, whats, or youre.
- For some examples, use very short spoken inputs such as Hi, Hello, Question, Okay, or Thanks when they fit the category.
- For some examples, use slightly noisy speech-recognition-like user text when it fits, such as helo, queston, can u hear me, or um hello.
- Avoid making every user input a complete written sentence; this is spoken-language data.
- Assistant replies must also vary, but stay short and ordinary.
- Do not copy any previous first user utterance listed below.
- Before returning JSON, check every user message and remove all punctuation from user content.

Previous first user utterances to avoid:
{previous_text}

Strict content rules:
- No role-playing, no acting, no pretend scenarios, no persona cards, no characters.
- Do not give the user or assistant a name, job, biography, age, location, relationship, or fictional background. The only allowed assistant identity is robot chatbot / robot assistant.
- Do not include medical, legal, financial, political, romantic, adult, violent, or unsafe content.
- Do not include tasks requiring factual expertise. Keep the examples about conversation behavior itself.
- Do not write "As an AI language model".
- Do not make the assistant verbose. Each assistant message must be at most {MAX_ASSISTANT_WORDS} words.
- Each user message should usually be at most {MAX_USER_WORDS} words.
- Messages must start with a user message and alternate user/assistant.
- Use 1 user turn for most categories. Use 2 or 3 user turns only when it helps, especially for multi_turn_basic_flow, clarification, or repair_correction.
- Do not include markdown, explanations, or comments.
- Punctuation is allowed in assistant messages, but not in user messages.

Output schema:
Return ONLY a valid JSON object with exactly this top-level key: "examples".
The value must be a list of exactly {batch_size} objects.
Each object must have exactly these keys:
- "category": the exact string "{category}"
- "messages": a list of chat messages, each with exactly "role" and "content"
- "tags": a list of short lowercase tags
- "difficulty": "basic"

Example object format:
{{
  "category": "{category}",
  "messages": [
    {{"role": "user", "content": "Hi"}},
    {{"role": "assistant", "content": "Hello! I am ready to help. What would you like to ask?"}}
  ],
  "tags": ["basic_conversation", "not_roleplay"],
  "difficulty": "basic"
}}

Return JSON only now."""


# -----------------------------
# Model generation
# -----------------------------


def render_and_generate(model, tokenizer, messages: List[Dict[str, str]], enable_thinking: bool) -> str:
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    inputs = tokenizer([rendered], return_tensors="pt").to(model.device)

    generated = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=DO_SAMPLE,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        top_k=TOP_K,
        min_p=MIN_P,
    )
    out_ids = generated[0][len(inputs.input_ids[0]) :].tolist()
    return tokenizer.decode(out_ids, skip_special_tokens=True)


def parse_teacher_examples(obj: Dict[str, Any], expected_category: str) -> Tuple[List[Example], List[str]]:
    errors: List[str] = []
    examples_raw = obj.get("examples")
    if not isinstance(examples_raw, list):
        return [], ["top-level key 'examples' is missing or not a list"]

    examples: List[Example] = []
    for i, r in enumerate(examples_raw):
        if not isinstance(r, dict):
            errors.append(f"example {i} is not an object")
            continue

        category = safe_str(r.get("category"))
        if category != expected_category:
            errors.append(f"example {i} category={category!r}; expected {expected_category!r}")
            continue

        raw_messages = r.get("messages")
        if not isinstance(raw_messages, list):
            errors.append(f"example {i} messages is not a list")
            continue

        messages: List[Message] = []
        for j, m in enumerate(raw_messages):
            if not isinstance(m, dict):
                errors.append(f"example {i} message {j} is not an object")
                continue
            role = safe_str(m.get("role")).lower()
            content = safe_str(m.get("content"))
            messages.append(Message(role=role, content=content))

        tags_raw = r.get("tags", [])
        tags = [normalize_text(t).replace(" ", "_") for t in tags_raw if safe_str(t)] if isinstance(tags_raw, list) else []
        difficulty = safe_str(r.get("difficulty")) or "basic"
        examples.append(Example(category=category, messages=messages, tags=tags, difficulty=difficulty))

    return examples, errors


def generate_teacher_batch(
    model,
    tokenizer,
    category: str,
    batch_size: int,
    batch_index: int,
    seed_hint: int,
    previous_first_user_utterances: Sequence[str],
    enable_thinking: bool,
    args: argparse.Namespace,
) -> Tuple[List[Example], List[str], str]:
    prompt = build_generation_prompt(
        category=category,
        batch_size=batch_size,
        batch_index=batch_index,
        seed_hint=seed_hint,
        previous_first_user_utterances=previous_first_user_utterances,
    )
    messages = [{"role": "user", "content": prompt}]
    all_errors: List[str] = []
    last_text = ""

    for attempt in range(1, args.retries + 1):
        out_text = render_and_generate(model, tokenizer, messages, enable_thinking)
        last_text = out_text
        obj = extract_json_obj(out_text)
        if not obj:
            err = f"attempt {attempt}: output was not valid JSON object"
            all_errors.append(err)
            messages.append({"role": "user", "content": "Invalid output. Return ONLY the requested JSON object with the examples list."})
            time.sleep(0.2)
            continue

        examples, parse_errors = parse_teacher_examples(obj, category)
        if parse_errors:
            all_errors.extend([f"attempt {attempt}: {e}" for e in parse_errors[:20]])

        valid, validation_errors = dedupe_and_validate(examples, allow_existing_fingerprints=set())
        if validation_errors:
            all_errors.extend([f"attempt {attempt}: {e}" for e in validation_errors[:20]])

        if len(valid) >= max(1, int(batch_size * args.min_valid_fraction)):
            return valid, all_errors, prompt

        messages.append(
            {
                "role": "user",
                "content": (
                    "The previous output did not contain enough valid examples. "
                    "Regenerate exactly the requested JSON. Keep assistant messages short, alternate user/assistant, "
                    "avoid role-play/persona content, and vary the user wording."
                ),
            }
        )
        time.sleep(0.2)

    return [], all_errors + ["failed to produce enough valid examples after retries"], prompt


# -----------------------------
# Validation and records
# -----------------------------


def validate_example(ex: Example, block_persona_setup: bool = True) -> Optional[str]:
    if ex.category not in ALLOWED_CATEGORIES:
        return f"invalid category {ex.category!r}"
    if ex.difficulty and ex.difficulty != "basic":
        return f"difficulty must be 'basic', got {ex.difficulty!r}"
    if not ex.messages:
        return "missing messages"
    if len(ex.messages) % 2 != 0:
        return "messages must contain user/assistant pairs"
    if len(ex.messages) // 2 > MAX_TURNS:
        return f"too many turns; max is {MAX_TURNS}"

    first_user_norm = ""
    for i, msg in enumerate(ex.messages):
        expected_role = "user" if i % 2 == 0 else "assistant"
        if msg.role != expected_role:
            return f"message {i} role {msg.role!r}; expected {expected_role!r}"
        text = safe_str(msg.content)
        if not text:
            return f"message {i} is empty"
        blocked = contains_roleplay_or_persona(text, block_persona_setup=block_persona_setup)
        if blocked:
            return f"message {i}: {blocked}"
        if msg.role == "assistant":
            if word_count(text) > MAX_ASSISTANT_WORDS:
                return f"assistant message {i} too long: {word_count(text)} words"
            if "as an ai language model" in text.lower():
                return "assistant uses 'as an AI language model'"
        else:
            if user_text_has_punctuation(text):
                return f"user message {i} contains punctuation marks; user spoken query must use only letters, numbers, and spaces"
            if word_count(text) > MAX_USER_WORDS:
                return f"user message {i} too long: {word_count(text)} words"
            if i == 0:
                first_user_norm = normalize_text(text)

    if not first_user_norm:
        return "missing first user utterance"

    if ex.category == "robot_identity":
        assistant_text = " ".join(m.content.lower() for m in ex.messages if m.role == "assistant")
        if not ("robot" in assistant_text and ("chatbot" in assistant_text or "assistant" in assistant_text)):
            return "robot_identity examples must explicitly identify the assistant as a robot chatbot or robot assistant"
        if any(bad in assistant_text for bad in ["human", "person", "my name is", "i am named"]):
            return "robot_identity answer should not claim human identity or invent a name"

    return None


def dedupe_and_validate(
    examples: Iterable[Example],
    allow_existing_fingerprints: Set[str],
    block_persona_setup: bool = True,
) -> Tuple[List[Example], List[str]]:
    seen = set(allow_existing_fingerprints)
    valid: List[Example] = []
    errors: List[str] = []

    for ex in examples:
        err = validate_example(ex, block_persona_setup=block_persona_setup)
        if err:
            errors.append(f"{ex.category}: {err}")
            continue
        fp = conversation_fingerprint(ex.messages)
        if fp in seen:
            errors.append(f"{ex.category}: duplicate conversation")
            continue
        seen.add(fp)
        valid.append(ex)

    return valid, errors


def load_existing_records(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    seen_keys: Set[str] = set()
    for path in paths:
        if not path or not path.exists():
            continue
        raw = read_json_or_jsonl(path)
        if not isinstance(raw, list):
            continue
        for r in raw:
            if not isinstance(r, dict):
                continue
            key = safe_str(r.get("record_key"))
            if key and key in seen_keys:
                continue
            if key:
                seen_keys.add(key)
            records.append(r)
    return records


def record_to_fingerprint(r: Dict[str, Any]) -> Optional[str]:
    raw_messages = r.get("messages")
    if not isinstance(raw_messages, list):
        return None
    messages: List[Message] = []
    for m in raw_messages:
        if not isinstance(m, dict):
            return None
        messages.append(Message(role=safe_str(m.get("role")).lower(), content=safe_str(m.get("content"))))
    if not messages:
        return None
    return conversation_fingerprint(messages)



def make_record(ex: Example, index: int, split: str, include_plain_text: bool) -> Dict[str, Any]:
    fp = conversation_fingerprint(ex.messages)
    messages = [{"role": m.role, "content": m.content} for m in ex.messages]
    record: Dict[str, Any] = {
        "id": f"basicrobotconv_qwen_{index:06d}",
        "record_key": f"basic_robot_chatbot_conversation_qwen_v7_plaintext_no_user_punctuation::{fp}",
        "split": split,
        "category": ex.category,
        "difficulty": "basic",
        "messages": messages,
        "turn_count": len(ex.messages) // 2,
        "input_modality": "spoken_language_transcript",
        "conversation_purpose": "basic_robot_chatbot_conversation_not_roleplay",
        "assistant_identity": "robot_chatbot",
        "tags": sorted(set(ex.tags + ["basic_conversation", "robot_chatbot", "spoken_language", "not_roleplay", ex.category])),
        "source": SOURCE_NAME,
        "created_at_unix": time.time(),
    }
    if ex.teacher_notes:
        record["teacher_notes"] = ex.teacher_notes
    if include_plain_text:
        record["text"] = make_plain_text(ex.messages)
    return record


def rebuild_records_with_splits(records: List[Dict[str, Any]], train_ratio: float, val_ratio: float) -> List[Dict[str, Any]]:
    total = len(records)
    for i, r in enumerate(records):
        r["id"] = f"basicrobotconv_qwen_{i + 1:06d}"
        r["split"] = split_name(i, total, train_ratio, val_ratio)
    return records


def dataset_statistics(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_split: Counter = Counter()
    by_category: Counter = Counter()
    by_turn_count: Counter = Counter()
    first_users: Set[str] = set()
    assistant_first_words: Set[str] = set()
    assistant_word_counts: List[int] = []

    for r in records:
        by_split[r.get("split", "")] += 1
        by_category[r.get("category", "")] += 1
        by_turn_count[str(r.get("turn_count", ""))] += 1
        messages = r.get("messages", [])
        if messages and isinstance(messages, list):
            first = messages[0]
            if isinstance(first, dict):
                first_users.add(normalize_text(first.get("content", "")))
            for m in messages:
                if isinstance(m, dict) and m.get("role") == "assistant":
                    content = safe_str(m.get("content"))
                    assistant_word_counts.append(word_count(content))
                    words = content.split()
                    if words:
                        assistant_first_words.add(words[0].lower().strip(".,!?;:"))

    avg_words = sum(assistant_word_counts) / len(assistant_word_counts) if assistant_word_counts else 0.0
    return {
        "record_count": len(records),
        "split_counts": dict(sorted(by_split.items())),
        "category_counts": dict(sorted(by_category.items())),
        "turn_count_distribution": dict(sorted(by_turn_count.items())),
        "unique_first_user_utterances": len(first_users),
        "unique_assistant_start_words": len(assistant_first_words),
        "average_assistant_words": round(avg_words, 2),
        "max_assistant_words_allowed": MAX_ASSISTANT_WORDS,
        "assistant_identity": "robot_chatbot",
        "plain_text_format": "<user>\n...\n<|assistant|>\n...",
        "teacher_generation_settings": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "top_k": TOP_K,
            "min_p": MIN_P,
            "do_sample": DO_SAMPLE,
            "max_new_tokens": MAX_NEW_TOKENS,
        },
        "source": SOURCE_NAME,
    }


# -----------------------------
# Category scheduling
# -----------------------------


def compute_equal_category_targets(target_records: int) -> Dict[str, int]:
    """Return nearly equal per-category targets that sum exactly to target_records."""
    n = len(ALLOWED_CATEGORIES)
    base = target_records // n
    remainder = target_records % n
    targets: Dict[str, int] = {}
    for i, cat in enumerate(ALLOWED_CATEGORIES):
        targets[cat] = base + (1 if i < remainder else 0)
    return targets


def choose_next_category_round_robin(
    category_counts: Counter,
    category_targets: Dict[str, int],
    category_pointer: int,
) -> Tuple[Optional[str], int]:
    """Choose the next unfinished category by strict round-robin order.

    This makes generation balanced because the script does not let one category
    keep growing while other categories are still below target.
    """
    n = len(ALLOWED_CATEGORIES)
    for offset in range(n):
        idx = (category_pointer + offset) % n
        cat = ALLOWED_CATEGORIES[idx]
        if category_counts[cat] < category_targets.get(cat, 0):
            return cat, (idx + 1) % n
    return None, category_pointer


# -----------------------------
# CLI and main
# -----------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Use a Qwen teacher model to generate a diverse basic spoken conversation dataset for a self-aware robot chatbot without role-playing."
    )
    p.add_argument("--model_name", default=DEFAULT_MODEL_NAME, help=f"Teacher model name. Default: {DEFAULT_MODEL_NAME}")
    p.add_argument("--out_jsonl", default="basic_conversation_qwen_dataset.jsonl", help="Output JSONL path.")
    p.add_argument("--out_json", default="", help="Optional output JSON list path.")
    p.add_argument("--stats_json", default="", help="Optional output statistics JSON path.")
    p.add_argument("--target_records", type=int, default=DEFAULT_TARGET_RECORDS, help=f"Target total records. Default: {DEFAULT_TARGET_RECORDS}.")
    p.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE, help=f"Teacher examples requested per generation call. Default: {DEFAULT_BATCH_SIZE}.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Random seed. Default: {DEFAULT_SEED}.")
    p.add_argument("--train_ratio", type=float, default=0.90, help="Train split ratio. Default: 0.90.")
    p.add_argument("--val_ratio", type=float, default=0.05, help="Validation split ratio. Default: 0.05.")
    p.add_argument("--no_plain_text", action="store_true", help="Do not add the plain-text training field. By default each record includes text in <user>/<|assistant|> format.")
    p.add_argument("--fresh_start", action="store_true", help="Ignore existing output files and start a new dataset. By default the script auto-resumes from existing outputs.")
    p.add_argument("--disable_thinking", action="store_true", help="Disable Qwen thinking mode. Recommended for dataset generation.")
    p.add_argument("--retries", type=int, default=3, help="Retries per teacher batch. Default: 3.")
    p.add_argument("--max_batches", type=int, default=0, help="Optional hard limit on generation batches. 0 means no explicit limit.")
    p.add_argument("--min_valid_fraction", type=float, default=0.50, help="Accept a teacher batch if this fraction is valid. Default: 0.50.")
    p.add_argument("--print_examples", type=int, default=5, help="Print this many output examples to stderr. Default: 5.")
    p.add_argument("--print_prompt_only", action="store_true", help="Print one prompt and exit without loading Qwen.")
    p.add_argument("--print_category_targets", action="store_true", help="Print balanced per-category targets and exit.")

    args = p.parse_args()

    if args.target_records <= 0:
        raise ValueError("--target_records must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch_size must be positive")
    if args.batch_size > 50:
        raise ValueError("--batch_size should be <= 50 for reliable JSON generation")
    if not (0 < args.train_ratio < 1):
        raise ValueError("--train_ratio must be between 0 and 1")
    if not (0 <= args.val_ratio < 1):
        raise ValueError("--val_ratio must be between 0 and 1")
    if args.train_ratio + args.val_ratio >= 1:
        raise ValueError("--train_ratio + --val_ratio must be less than 1")
    if not (0 < args.min_valid_fraction <= 1):
        raise ValueError("--min_valid_fraction must be between 0 and 1")

    return args


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    out_jsonl = Path(args.out_jsonl)
    out_json = Path(args.out_json) if args.out_json else None
    stats_json = Path(args.stats_json) if args.stats_json else None

    category_targets = compute_equal_category_targets(args.target_records)

    if args.print_category_targets:
        print(json.dumps(category_targets, ensure_ascii=False, indent=2))
        return

    if args.print_prompt_only:
        prompt = build_generation_prompt(
            category="greeting",
            batch_size=min(args.batch_size, 5),
            batch_index=1,
            seed_hint=args.seed,
            previous_first_user_utterances=[],
        )
        print(prompt)
        return

    records: List[Dict[str, Any]] = []
    if not args.fresh_start:
        load_paths = [out_jsonl]
        if out_json:
            load_paths.append(out_json)
        records = load_existing_records(load_paths)
        if records:
            print(f"[auto-resume] loaded {len(records)} existing records", file=sys.stderr)
    else:
        print("[fresh-start] ignoring any existing output files", file=sys.stderr)


    existing_fps: Set[str] = set()
    first_user_utterances: List[str] = []
    for r in records:
        fp = record_to_fingerprint(r)
        if fp:
            existing_fps.add(fp)
        messages = r.get("messages", [])
        if isinstance(messages, list) and messages and isinstance(messages[0], dict):
            first_user_utterances.append(safe_str(messages[0].get("content")))

    category_counts = Counter(r.get("category", "") for r in records)

    print("[balance] equal per-category targets:", file=sys.stderr)
    for cat in ALLOWED_CATEGORIES:
        print(f"  - {cat}: current={category_counts[cat]} target={category_targets[cat]}", file=sys.stderr)

    print(
        f"[generation] temperature={TEMPERATURE} top_p={TOP_P} top_k={TOP_K} "
        f"min_p={MIN_P} do_sample={DO_SAMPLE} max_new_tokens={MAX_NEW_TOKENS}",
        file=sys.stderr,
    )

    print(f"[model] loading {args.model_name}", file=sys.stderr)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype="auto",
        device_map="auto",
    )
    model.eval()

    enable_thinking = not args.disable_thinking
    batch_index = 0
    category_pointer = 0
    total_valid_added = 0
    total_invalid = 0
    max_batches = args.max_batches if args.max_batches > 0 else 10_000_000

    with torch.inference_mode():
        while len(records) < args.target_records and batch_index < max_batches:
            category, category_pointer = choose_next_category_round_robin(
                category_counts=category_counts,
                category_targets=category_targets,
                category_pointer=category_pointer,
            )

            if category is None:
                print("[balance] all category targets are complete", file=sys.stderr)
                break

            batch_index += 1
            remaining_total = args.target_records - len(records)
            remaining_category = category_targets[category] - category_counts[category]
            request_n = min(args.batch_size, remaining_total, remaining_category)

            if request_n <= 0:
                continue

            seed_hint = rng.randint(1, 10_000_000)

            print(
                f"[batch {batch_index}] START category={category} request={request_n} "
                f"category_count={category_counts[category]}/{category_targets[category]} "
                f"current_records={len(records)}/{args.target_records}",
                file=sys.stderr,
            )

            examples, errors, _prompt = generate_teacher_batch(
                model=model,
                tokenizer=tokenizer,
                category=category,
                batch_size=request_n,
                batch_index=batch_index,
                seed_hint=seed_hint,
                previous_first_user_utterances=first_user_utterances,
                enable_thinking=enable_thinking,
                args=args,
            )

            valid, validation_errors = dedupe_and_validate(
                examples,
                allow_existing_fingerprints=existing_fps,
                block_persona_setup=True,
            )
            errors = errors + validation_errors
            total_invalid += len(errors)

            if errors:
                print(f"[batch {batch_index}] validation/errors={len(errors)}", file=sys.stderr)
                for e in errors[:8]:
                    print(f"  - {e}", file=sys.stderr)

            if not valid:
                print(f"[batch {batch_index}] no valid examples accepted", file=sys.stderr)
                continue

            for ex in valid:
                if len(records) >= args.target_records:
                    break
                fp = conversation_fingerprint(ex.messages)
                if fp in existing_fps:
                    continue
                existing_fps.add(fp)
                first_user_utterances.append(ex.messages[0].content)
                category_counts[ex.category] += 1
                records.append(make_record(ex, index=len(records) + 1, split="train", include_plain_text=not args.no_plain_text))
                total_valid_added += 1

            records = rebuild_records_with_splits(records, args.train_ratio, args.val_ratio)
            write_jsonl_atomic(out_jsonl, records)
            if out_json:
                write_json_atomic(out_json, records)
            if stats_json:
                write_json_atomic(stats_json, dataset_statistics(records))

            print(
                f"[batch {batch_index}] OK accepted={min(len(valid), request_n)} "
                f"category_count={category_counts[category]}/{category_targets[category]} "
                f"total_records={len(records)}",
                file=sys.stderr,
            )

    if len(records) < args.target_records:
        print(
            f"[warning] stopped with {len(records)} records, below target {args.target_records}. "
            f"Increase --max_batches or lower --target_records.",
            file=sys.stderr,
        )

    records = rebuild_records_with_splits(records, args.train_ratio, args.val_ratio)
    write_jsonl_atomic(out_jsonl, records)
    if out_json:
        write_json_atomic(out_json, records)
    stats = dataset_statistics(records)
    if stats_json:
        write_json_atomic(stats_json, stats)

    print(f"[done] wrote {len(records)} records to {out_jsonl}", file=sys.stderr)
    if out_json:
        print(f"[done] wrote JSON list to {out_json}", file=sys.stderr)
    if stats_json:
        print(f"[done] wrote stats to {stats_json}", file=sys.stderr)
    print(f"[done] new_valid_added={total_valid_added} total_invalid_or_duplicate={total_invalid}", file=sys.stderr)
    print("[stats] " + json.dumps(stats, ensure_ascii=False, indent=2), file=sys.stderr)

    n = max(0, min(args.print_examples, len(records)))
    if n:
        print(f"[examples] showing {n} records", file=sys.stderr)
        for r in records[:n]:
            print(json.dumps(r, ensure_ascii=False, indent=2), file=sys.stderr)


if __name__ == "__main__":
    main()
