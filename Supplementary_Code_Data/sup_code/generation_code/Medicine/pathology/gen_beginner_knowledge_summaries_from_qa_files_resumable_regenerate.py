#!/usr/bin/env python3
"""
Auto-resumable beginner necessary-knowledge summary generator using Qwen3.

This script reads two existing Q/A files:
1. a 5w1h2ex Q/A JSON or JSONL file
2. a strictcot4 Q/A JSON or JSONL file

It groups records by subject, unit, chapter, section, and topic. For each topic,
it generates ONE beginner-friendly summary that contains the necessary knowledge
needed to answer the questions from BOTH input files.

Normal mode:
- Skips a topic if a complete summary already exists for the same QA set.

Regeneration mode:
- Use --regenerate_from_start.
- Regenerates from the first topic to the last topic.
- Appends new summaries to the same output JSON.
- Uses previous summaries for the same QA set as negative context.
- Tells the model to focus on different necessary knowledge.
- Automatically resumes the latest incomplete regeneration pass.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


TEMPERATURE = 0.6
TOP_P = 0.95
TOP_K = 20
MIN_P = 0.0
DO_SAMPLE = True
MAX_NEW_TOKENS = 32768

DEFAULT_AUDIENCE = "absolute beginners with no biology background"

MIN_SUMMARY_WORDS = 180
MAX_SUMMARY_WORDS = 230

DEFAULT_SUMMARY_CONSTRAINTS = f"""- Each summary must be exactly one paragraph.
- Do not use bullet points, numbered lists, headings, tables, or markdown.
- Each summary should usually be {MIN_SUMMARY_WORDS} to {MAX_SUMMARY_WORDS} words.
- Use beginner-friendly language.
- Avoid jargon when possible.
- If a technical term is necessary, define it immediately in simple words.
- Do not mention any dataset, source text, prompt, generated table of contents, or generated topics.
- Do not say phrases like "this section explains", "this topic covers", "the questions ask", or "the answer is".
- Make the paragraph self-contained enough to be understandable by a beginner.
- Keep the tone educational and neutral.
"""


@dataclass
class QAItem:
    source_label: str
    required_question_type: str
    question: str
    answer: str
    record_key: str = ""


@dataclass
class TopicGroup:
    subject: str
    unit_idx: int
    chapter_idx: int
    section_idx: int
    section_key: str
    unit: str
    chapter: str
    section: str
    topic_idx_within_section: int
    topic: str
    focus_topic: str
    qa_5w1h2ex: List[QAItem] = field(default_factory=list)
    qa_strictcot4: List[QAItem] = field(default_factory=list)

    def group_record_key(self) -> str:
        return "\u241F".join(
            [
                "beginner_knowledge_summary_from_qa_v1",
                self.subject,
                self.section_key,
                str(self.topic_idx_within_section),
                self.topic,
            ]
        )

    def qa_set_key(self) -> str:
        parts: List[str] = []

        for qa in self.all_qas():
            parts.append(
                "\u241F".join(
                    [
                        qa.source_label,
                        qa.required_question_type,
                        normalize_question(qa.question),
                        safe_str(qa.answer).lower(),
                    ]
                )
            )

        joined = "\n".join(sorted(parts))
        return hashlib.sha1(joined.encode("utf-8")).hexdigest()

    def summary_record_key(self, generation_run_id: str = "") -> str:
        base = "\u241F".join(
            [
                self.group_record_key(),
                self.qa_set_key(),
                "with_necessary_knowledge",
            ]
        )

        if generation_run_id:
            return "\u241F".join([base, "run", generation_run_id])

        return base

    def all_qas(self) -> List[QAItem]:
        return self.qa_5w1h2ex + self.qa_strictcot4

    def label(self) -> str:
        return f'unit "{self.unit}", chapter "{self.chapter}", section "{self.section}", topic "{self.topic}"'


def read_json_or_jsonl(path: Path) -> Any:
    last_err: Optional[Exception] = None

    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            text = path.read_text(encoding=enc)
        except UnicodeDecodeError as e:
            last_err = e
            continue

        text = text.lstrip("\ufeff").strip()

        if not text:
            return []

        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            records: List[Any] = []
            ok = True

            for line_no, line in enumerate(text.splitlines(), start=1):
                line = line.strip()

                if not line:
                    continue

                try:
                    records.append(json.loads(line))
                except Exception as line_err:
                    ok = False
                    last_err = RuntimeError(
                        f"Failed to parse {path} as JSON or JSONL near line {line_no}: {line_err}"
                    )
                    break

            if ok and records:
                return records

            last_err = e

    if last_err:
        raise last_err

    raise RuntimeError(f"Unable to read JSON file: {path}")


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

    os.replace(tmp_path, path)


def safe_str(x: Any) -> str:
    if x is None:
        return ""

    return re.sub(r"\s+", " ", str(x).strip())


def safe_int(x: Any, default: int = -1) -> int:
    try:
        return int(x)
    except Exception:
        return default


def word_count(s: str) -> int:
    return len([w for w in re.split(r"\s+", s.strip()) if w])


def normalize_question(q: str) -> str:
    q = safe_str(q).lower()
    q = re.sub(r"[^a-z0-9]+", " ", q)
    return re.sub(r"\s+", " ", q).strip()


def load_qa_records(path: Path, source_label: str) -> List[Dict[str, Any]]:
    raw = read_json_or_jsonl(path)

    if not isinstance(raw, list):
        raise ValueError(f"{source_label} input must be a JSON list or JSONL records: {path}")

    records = [r for r in raw if isinstance(r, dict)]

    if not records:
        raise ValueError(f"{source_label} input contains no valid object records: {path}")

    usable = [r for r in records if safe_str(r.get("question")) and safe_str(r.get("answer"))]

    if not usable:
        raise ValueError(f"{source_label} input contains no records with both question and answer: {path}")

    return usable


def infer_subject(records: Iterable[Dict[str, Any]]) -> str:
    subjects = [safe_str(r.get("subject")) for r in records if safe_str(r.get("subject"))]

    if not subjects:
        return "subject"

    counts: Dict[str, int] = {}

    for s in subjects:
        counts[s] = counts.get(s, 0) + 1

    return max(counts.items(), key=lambda kv: kv[1])[0]


def make_group_id(r: Dict[str, Any]) -> Tuple[Any, ...]:
    subject = safe_str(r.get("subject"))
    unit_idx = safe_int(r.get("unit_idx"))
    chapter_idx = safe_int(r.get("chapter_idx"))
    section_idx = safe_int(r.get("section_idx"))
    section_key = safe_str(r.get("section_key"))
    unit = safe_str(r.get("unit"))
    chapter = safe_str(r.get("chapter"))
    section = safe_str(r.get("section"))
    topic_idx = safe_int(r.get("topic_idx_within_section"))
    topic = safe_str(r.get("topic")) or safe_str(r.get("focus_topic"))

    return (
        subject,
        unit_idx,
        chapter_idx,
        section_idx,
        section_key,
        unit,
        chapter,
        section,
        topic_idx,
        topic,
    )


def group_qa_records(
    records_5w1h2ex: List[Dict[str, Any]],
    records_strictcot4: List[Dict[str, Any]],
    subject_override: str,
) -> List[TopicGroup]:
    all_records = records_5w1h2ex + records_strictcot4
    inferred_subject = subject_override.strip() or infer_subject(all_records)

    groups: "OrderedDict[Tuple[Any, ...], TopicGroup]" = OrderedDict()
    seen_questions_by_group: Dict[Tuple[Any, ...], Set[str]] = {}

    def add_record(r: Dict[str, Any], source_label: str) -> None:
        gid = make_group_id(r)

        (
            subject,
            unit_idx,
            chapter_idx,
            section_idx,
            section_key,
            unit,
            chapter,
            section,
            topic_idx,
            topic,
        ) = gid

        subject = subject_override.strip() or safe_str(subject) or inferred_subject
        topic = safe_str(topic) or safe_str(r.get("focus_topic")) or "Untitled topic"
        focus_topic = safe_str(r.get("focus_topic")) or topic

        gid = (
            subject,
            unit_idx,
            chapter_idx,
            section_idx,
            section_key,
            unit,
            chapter,
            section,
            topic_idx,
            topic,
        )

        if gid not in groups:
            groups[gid] = TopicGroup(
                subject=subject,
                unit_idx=unit_idx,
                chapter_idx=chapter_idx,
                section_idx=section_idx,
                section_key=section_key,
                unit=unit,
                chapter=chapter,
                section=section,
                topic_idx_within_section=topic_idx,
                topic=topic,
                focus_topic=focus_topic,
            )
            seen_questions_by_group[gid] = set()

        question = safe_str(r.get("question"))
        answer = safe_str(r.get("answer"))
        nq = normalize_question(question)

        if nq in seen_questions_by_group[gid]:
            return

        seen_questions_by_group[gid].add(nq)

        qa = QAItem(
            source_label=source_label,
            required_question_type=safe_str(r.get("required_question_type")),
            question=question,
            answer=answer,
            record_key=safe_str(r.get("record_key")),
        )

        if source_label == "5w1h2ex":
            groups[gid].qa_5w1h2ex.append(qa)
        elif source_label == "strictcot4":
            groups[gid].qa_strictcot4.append(qa)
        else:
            raise ValueError(f"Unknown source_label: {source_label}")

    for r in records_5w1h2ex:
        add_record(r, "5w1h2ex")

    for r in records_strictcot4:
        add_record(r, "strictcot4")

    return list(groups.values())


_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json_obj(text: str) -> Optional[Dict[str, Any]]:
    m = _JSON_OBJ_RE.search(text.strip())

    if not m:
        return None

    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None

    return obj if isinstance(obj, dict) else None


def extract_summary_json(text: str) -> Optional[Dict[str, str]]:
    obj = extract_json_obj(text)

    if not obj:
        return None

    summary = obj.get("summary")

    if not isinstance(summary, str) or not summary.strip():
        return None

    return {"summary": summary.strip()}


def validate_summary(summary: str) -> Optional[str]:
    s = summary.strip()
    wc = word_count(s)

    if not s:
        return "summary is empty"

    if "\n" in s:
        return "summary must be exactly one paragraph with no line breaks"

    if re.match(r"^\s*([-*•]|\d+[.)])\s+", s):
        return "summary must not be a bullet or numbered list"

    if wc < MIN_SUMMARY_WORDS:
        return f"summary is too short ({wc} words; minimum {MIN_SUMMARY_WORDS})"

    if wc > MAX_SUMMARY_WORDS:
        return f"summary is too long ({wc} words; maximum {MAX_SUMMARY_WORDS})"

    lowered = s.lower()

    banned_phrases = [
        "this section explains",
        "this topic covers",
        "the generated topic",
        "the generated section",
        "provided text",
        "source text",
        "dataset",
        "as an ai",
        "the questions ask",
        "the answer is",
    ]

    for phrase in banned_phrases:
        if phrase in lowered:
            return f"summary should not contain the phrase '{phrase}'"

    return None


def format_qa_items(items: List[QAItem]) -> str:
    if not items:
        return "None."

    lines: List[str] = []

    for i, qa in enumerate(items, start=1):
        answer = qa.answer

        qtype = qa.required_question_type or "unknown"

        lines.append(
            f"{i}. Type: {qtype}\n"
            f"Question: {qa.question}\n"
            f"Answer: {answer}"
        )

    return "\n\n".join(lines)


def complete_summary_record(r: Dict[str, Any]) -> bool:
    return (
        isinstance(r.get("summary"), str)
        and bool(r.get("summary", "").strip())
        and not safe_str(r.get("error"))
    )


def record_matches_same_qa_set(r: Dict[str, Any], group: TopicGroup) -> bool:
    record_group_key = safe_str(r.get("group_record_key"))
    record_qa_set_key = safe_str(r.get("qa_set_key"))

    if record_qa_set_key:
        return record_qa_set_key == group.qa_set_key()

    return record_group_key == group.group_record_key()


def previous_summary_records_for_same_qa_set(
    records: List[Dict[str, Any]],
    group: TopicGroup,
    current_generation_run_id: str,
) -> List[Dict[str, Any]]:
    previous: List[Dict[str, Any]] = []

    for r in records:
        if not complete_summary_record(r):
            continue

        if not record_matches_same_qa_set(r, group):
            continue

        if current_generation_run_id and safe_str(r.get("generation_run_id")) == current_generation_run_id:
            continue

        previous.append(r)

    return previous


def format_previous_summaries(
    records: List[Dict[str, Any]],
    group: TopicGroup,
    current_generation_run_id: str,
) -> Tuple[str, int]:
    previous_records = previous_summary_records_for_same_qa_set(
        records=records,
        group=group,
        current_generation_run_id=current_generation_run_id,
    )

    if not previous_records:
        return "None.", 0

    lines: List[str] = []

    for i, r in enumerate(previous_records, start=1):
        summary = safe_str(r.get("summary"))

        generation_run_id = safe_str(r.get("generation_run_id")) or "original"
        generation_round = r.get("generation_round", "")

        lines.append(
            f"{i}. generation_run_id: {generation_run_id}; generation_round: {generation_round}\n"
            f"Previous summary: {summary}"
        )

    return "\n\n".join(lines), len(previous_records)


def build_summary_prompt(
    subject: str,
    group: TopicGroup,
    previous_summaries_text: str,
    previous_summary_count: int,
    regenerate_from_start: bool,
) -> str:
    qas_5w = format_qa_items(group.qa_5w1h2ex)
    qas_sc = format_qa_items(group.qa_strictcot4)

    if regenerate_from_start and previous_summary_count > 0:
        regeneration_instruction = f"""Previous summaries generated from the same QA set:
{previous_summaries_text}

Regeneration instruction:
Write a NEW summary for the same QA set. The new summary must not be the same as any previous summary above. It must not merely paraphrase the previous summaries. It should still contain necessary answer-relevant knowledge, but it must focus on different important knowledge that was not emphasized before. Prefer missing prerequisite ideas, missing distinctions, missing mechanisms, missing examples, missing rule explanations, missing locations, missing comparisons, missing sequences, or missing connections among concepts. It is acceptable to repeat unavoidable core terms, but the main emphasis, examples, and explanatory angle must be different.
"""
    else:
        regeneration_instruction = """Previous summaries generated from the same QA set:
None.

Regeneration instruction:
This is the first summary for this QA set, so focus on the most important necessary knowledge for answering the listed questions.
"""

    return f"""You are a professor teaching {subject}.

Write ONE beginner-friendly summary for the topic below.

Target audience:
- {DEFAULT_AUDIENCE}

Course location:
- Unit: {group.unit}
- Chapter: {group.chapter}
- Section: {group.section}
- Topic: {group.topic}

5w1h2ex questions and answers for this topic:
{qas_5w}

strictcot4 questions and answers for this topic:
{qas_sc}

{regeneration_instruction}

Task:
Write one paragraph that contains necessary prerequisite and answer-relevant knowledge needed to answer the listed questions from BOTH files. It should teach essential definitions, facts, mechanisms, rules, locations, comparisons, sequences, calculations, and examples that are needed for those questions. It should be beginner-friendly and self-contained, but it should not copy the questions or answers verbatim.

Summary constraints:
{DEFAULT_SUMMARY_CONSTRAINTS}

OUTPUT REQUIREMENTS:
Return ONLY a valid JSON object with EXACTLY this key:
{{
  "summary": "..."
}}
No extra keys. No markdown. No commentary.
"""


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


def generate_summary(
    model,
    tokenizer,
    prompt: str,
    enable_thinking: bool,
    retries: int,
) -> Dict[str, str]:
    messages = [{"role": "user", "content": prompt}]

    for _ in range(retries):
        out_text = render_and_generate(model, tokenizer, messages, enable_thinking)
        obj = extract_summary_json(out_text)

        if not obj:
            messages.append(
                {
                    "role": "user",
                    "content": 'Invalid output. Return ONLY valid JSON exactly like {"summary":"..."}.',
                }
            )
            time.sleep(0.25)
            continue

        quality_error = validate_summary(obj["summary"])

        if quality_error:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"The previous output is not suitable: {quality_error}. "
                        f"Rewrite the summary as exactly one paragraph with {MIN_SUMMARY_WORDS} to "
                        f"{MAX_SUMMARY_WORDS} words. Do not use bullets, headings, markdown, or line breaks. "
                        "Return ONLY JSON."
                    ),
                }
            )
            time.sleep(0.25)
            continue

        return obj

    raise RuntimeError("Failed to generate valid summary JSON after retries.")


def load_existing_output(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []

    raw = read_json_or_jsonl(path)

    if not isinstance(raw, list):
        return []

    return [r for r in raw if isinstance(r, dict)]


def index_existing_records(records: List[Dict[str, Any]]) -> Dict[str, int]:
    key_to_pos: Dict[str, int] = {}

    for i, r in enumerate(records):
        record_key = safe_str(r.get("record_key"))

        if record_key:
            key_to_pos[record_key] = i

    return key_to_pos


def has_complete_summary_for_same_qa_set(records: List[Dict[str, Any]], group: TopicGroup) -> bool:
    for r in records:
        if complete_summary_record(r) and record_matches_same_qa_set(r, group):
            return True

    return False


def index_complete_records_for_run(
    records: List[Dict[str, Any]],
    generation_run_id: str,
    topic_groups: List[TopicGroup],
) -> Set[str]:
    done: Set[str] = set()

    valid_record_keys = {
        group.summary_record_key(generation_run_id=generation_run_id): group.group_record_key()
        for group in topic_groups
    }

    for r in records:
        if safe_str(r.get("generation_run_id")) != generation_run_id:
            continue

        if not complete_summary_record(r):
            continue

        record_key = safe_str(r.get("record_key"))

        if record_key in valid_record_keys:
            done.add(valid_record_keys[record_key])

    return done


def complete_count_for_run(
    records: List[Dict[str, Any]],
    generation_run_id: str,
    topic_groups: List[TopicGroup],
) -> int:
    return len(index_complete_records_for_run(records, generation_run_id, topic_groups))


def existing_regeneration_run_ids(records: List[Dict[str, Any]]) -> List[str]:
    run_times: Dict[str, float] = {}

    for r in records:
        if not bool(r.get("regenerate_from_start")):
            continue

        run_id = safe_str(r.get("generation_run_id"))

        if not run_id:
            continue

        updated = r.get("updated_at_unix")

        try:
            updated_float = float(updated)
        except Exception:
            updated_float = 0.0

        run_times[run_id] = max(run_times.get(run_id, 0.0), updated_float)

    return [
        run_id
        for run_id, _ in sorted(run_times.items(), key=lambda kv: kv[1], reverse=True)
    ]


def choose_generation_run_id(records: List[Dict[str, Any]], topic_groups: List[TopicGroup]) -> str:
    run_ids = existing_regeneration_run_ids(records)

    for run_id in run_ids:
        complete_count = complete_count_for_run(records, run_id, topic_groups)

        if 0 < complete_count < len(topic_groups):
            return run_id

    return time.strftime("regen_%Y%m%d_%H%M%S")


def count_complete_previous_records_for_same_qa_set(records: List[Dict[str, Any]], group: TopicGroup) -> int:
    count = 0

    for r in records:
        if complete_summary_record(r) and record_matches_same_qa_set(r, group):
            count += 1

    return count


def upsert_record_by_record_key(
    records: List[Dict[str, Any]],
    key_to_pos: Dict[str, int],
    record: Dict[str, Any],
) -> None:
    record_key = safe_str(record.get("record_key"))

    if not record_key:
        raise ValueError("Cannot upsert output record without record_key.")

    if record_key in key_to_pos:
        records[key_to_pos[record_key]] = record
    else:
        key_to_pos[record_key] = len(records)
        records.append(record)


def output_base_record(group: TopicGroup) -> Dict[str, Any]:
    qtypes_5w = sorted({q.required_question_type for q in group.qa_5w1h2ex if q.required_question_type})
    qtypes_sc = sorted({q.required_question_type for q in group.qa_strictcot4 if q.required_question_type})
    all_qas = group.all_qas()

    return {
        "subject": group.subject,
        "unit_idx": group.unit_idx,
        "chapter_idx": group.chapter_idx,
        "section_idx": group.section_idx,
        "section_key": group.section_key,
        "unit": group.unit,
        "chapter": group.chapter,
        "section": group.section,
        "topic_idx_within_section": group.topic_idx_within_section,
        "topic": group.topic,
        "focus_topic": group.focus_topic,
        "summary_scope": "topic_level_necessary_knowledge_from_5w1h2ex_and_strictcot4_questions",
        "qa_count_5w1h2ex": len(group.qa_5w1h2ex),
        "qa_count_strictcot4": len(group.qa_strictcot4),
        "qa_count_total": len(all_qas),
        "question_types_5w1h2ex": qtypes_5w,
        "question_types_strictcot4": qtypes_sc,
        "source_record_keys_5w1h2ex": [q.record_key for q in group.qa_5w1h2ex if q.record_key],
        "source_record_keys_strictcot4": [q.record_key for q in group.qa_strictcot4 if q.record_key],
        "group_record_key": group.group_record_key(),
        "qa_set_key": group.qa_set_key(),
    }


def make_summary_output_record(
    group: TopicGroup,
    summary: str,
    error: str,
    generation_run_id: str,
    generation_round: int,
    regenerate_from_start: bool,
    previous_summary_count_used: int,
) -> Dict[str, Any]:
    base = output_base_record(group)

    return {
        **base,
        "record_key": group.summary_record_key(generation_run_id=generation_run_id),
        "summary_kind": "with_necessary_knowledge",
        "summary": summary,
        "summary_source": "teacher_generated_from_5w1h2ex_and_strictcot4_qas",
        "regenerate_from_start": regenerate_from_start,
        "generation_run_id": generation_run_id,
        "generation_round": generation_round,
        "previous_summary_count_used": previous_summary_count_used,
        "error": error,
        "updated_at_unix": time.time(),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Generate beginner necessary-knowledge summaries from 5w1h2ex and strictcot4 QA files. "
            "Can either resume normally or regenerate all topics and append a new pass."
        )
    )

    p.add_argument(
        "--subject",
        default="",
        help="Subject name. If omitted, the script infers it from the input QA records.",
    )

    p.add_argument(
        "--model_name",
        default="Qwen/Qwen3-14B",
    )

    p.add_argument(
        "--qa_5w1h2ex_json",
        required=True,
        help="Input JSON/JSONL file containing the 5w1h2ex QA records.",
    )

    p.add_argument(
        "--qa_strictcot4_json",
        required=True,
        help="Input JSON/JSONL file containing the strictcot4 QA records.",
    )

    p.add_argument(
        "--out_json",
        default="",
        help=(
            "Output JSON for summaries that contain necessary knowledge. "
            "Default: {subject}_beginner_summaries_with_necessary_knowledge_from_5w1h2ex_strictcot4.json"
        ),
    )

    p.add_argument(
        "--regenerate_from_start",
        action="store_true",
        help=(
            "Regenerate every topic from start to end and append new summaries to the existing output JSON. "
            "Previous summaries from the same QA set are used so the new summaries focus on different things."
        ),
    )
    
    p.add_argument(
        "--force_new_regeneration",
        action="store_true",
        help=(
            "When used with --regenerate_from_start, start a brand-new regeneration pass "
            "even if an incomplete regeneration run already exists."
        ),
    )

    p.add_argument(
        "--disable_thinking",
        action="store_true",
        help="Turn OFF thinking mode. Thinking mode is enabled by default.",
    )

    p.add_argument(
        "--retries",
        type=int,
        default=2,
        help="Number of model retries per topic. Default: 2.",
    )

    return p.parse_args()


def main() -> None:
    args = parse_args()

    qa_5w1h2ex_path = Path(args.qa_5w1h2ex_json)
    qa_strictcot4_path = Path(args.qa_strictcot4_json)

    if not qa_5w1h2ex_path.exists():
        raise FileNotFoundError(f"Missing 5w1h2ex QA input: {qa_5w1h2ex_path}")

    if not qa_strictcot4_path.exists():
        raise FileNotFoundError(f"Missing strictcot4 QA input: {qa_strictcot4_path}")

    records_5w1h2ex = load_qa_records(qa_5w1h2ex_path, "5w1h2ex")
    records_strictcot4 = load_qa_records(qa_strictcot4_path, "strictcot4")

    subject = args.subject.strip() or infer_subject(records_5w1h2ex + records_strictcot4)

    if not subject:
        raise ValueError("Subject could not be inferred. Please pass --subject.")

    out_path = (
        Path(args.out_json)
        if args.out_json
        else Path(f"{subject}_beginner_summaries_with_necessary_knowledge_from_5w1h2ex_strictcot4.json")
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)

    topic_groups = group_qa_records(
        records_5w1h2ex,
        records_strictcot4,
        subject_override=subject,
    )

    if not topic_groups:
        raise RuntimeError("No topic groups could be created from the input QA files.")

    records = load_existing_output(out_path)
    key_to_pos = index_existing_records(records)

    generation_run_id = ""
    current_run_complete_keys: Set[str] = set()

    if args.regenerate_from_start:
        if args.force_new_regeneration:
            generation_run_id = time.strftime("regen_%Y%m%d_%H%M%S")
            current_run_complete_keys = set()
        else:
            generation_run_id = choose_generation_run_id(records, topic_groups)
            current_run_complete_keys = index_complete_records_for_run(
                records=records,
                generation_run_id=generation_run_id,
                topic_groups=topic_groups,
            )

        print(
            f"[regenerate] regenerate_from_start=True generation_run_id={generation_run_id} "
            f"current_run_complete={len(current_run_complete_keys)}",
            file=sys.stderr,
        )

    if out_path.exists():
        print(
            f"[auto-resume] loaded {len(records)} existing summary records from {out_path}",
            file=sys.stderr,
        )

    print(
        f"[input] 5w1h2ex records={len(records_5w1h2ex)} "
        f"strictcot4 records={len(records_strictcot4)} "
        f"topic_groups={len(topic_groups)} "
        f"subject={subject}",
        file=sys.stderr,
    )

    enable_thinking = not args.disable_thinking

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype="auto",
        device_map="auto",
    )

    model.eval()

    total_generated = 0
    total_failed = 0
    total_skipped = 0

    total_groups = len(topic_groups)

    with torch.inference_mode():
        for group_i, group in enumerate(topic_groups, start=1):
            group_key = group.group_record_key()

            if args.regenerate_from_start:
                if group_key in current_run_complete_keys:
                    total_skipped += 1
                    print(
                        f"[topic {group_i}/{total_groups}] SKIP already complete in regeneration run: {group.label()}",
                        file=sys.stderr,
                    )
                    continue
            else:
                if has_complete_summary_for_same_qa_set(records, group):
                    total_skipped += 1
                    print(
                        f"[topic {group_i}/{total_groups}] SKIP complete for same QA set: {group.label()}",
                        file=sys.stderr,
                    )
                    continue

            previous_summaries_text, previous_summary_count_used = format_previous_summaries(
                records=records,
                group=group,
                current_generation_run_id=generation_run_id,
            )

            previous_total_count = count_complete_previous_records_for_same_qa_set(records, group)

            if args.regenerate_from_start:
                generation_round = previous_total_count + 1
            else:
                generation_round = 1

            print(
                f"[topic {group_i}/{total_groups}] START: {group.label()} "
                f"(5w1h2ex={len(group.qa_5w1h2ex)}, "
                f"strictcot4={len(group.qa_strictcot4)}, "
                f"regenerate={args.regenerate_from_start}, "
                f"previous_summaries_for_same_qa_set={previous_total_count}, "
                f"previous_used={previous_summary_count_used})",
                file=sys.stderr,
            )

            prompt = build_summary_prompt(
                subject=subject,
                group=group,
                previous_summaries_text=previous_summaries_text,
                previous_summary_count=previous_summary_count_used,
                regenerate_from_start=args.regenerate_from_start,
            )

            try:
                summary_obj = generate_summary(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    enable_thinking=enable_thinking,
                    retries=max(1, args.retries),
                )

                record = make_summary_output_record(
                    group=group,
                    summary=summary_obj["summary"],
                    error="",
                    generation_run_id=generation_run_id,
                    generation_round=generation_round,
                    regenerate_from_start=args.regenerate_from_start,
                    previous_summary_count_used=previous_summary_count_used,
                )

                upsert_record_by_record_key(records, key_to_pos, record)
                write_json_atomic(out_path, records)

                if args.regenerate_from_start:
                    current_run_complete_keys.add(group_key)

                total_generated += 1

                print(
                    f"[topic {group_i}/{total_groups}] OK: {group.topic}",
                    file=sys.stderr,
                )

            except Exception as e:
                record = make_summary_output_record(
                    group=group,
                    summary="",
                    error=str(e),
                    generation_run_id=generation_run_id,
                    generation_round=generation_round,
                    regenerate_from_start=args.regenerate_from_start,
                    previous_summary_count_used=previous_summary_count_used,
                )

                upsert_record_by_record_key(records, key_to_pos, record)
                write_json_atomic(out_path, records)

                total_failed += 1

                print(
                    f"[topic {group_i}/{total_groups}] FAILED: {group.topic} -> {e}",
                    file=sys.stderr,
                )

    print(
        f"\nDone. topic_groups={total_groups} "
        f"new_generated={total_generated} "
        f"skipped_complete={total_skipped} "
        f"failed={total_failed} "
        f"records={len(records)} "
        f"regenerate_from_start={args.regenerate_from_start} "
        f"generation_run_id={generation_run_id}",
        file=sys.stderr,
    )

    print(f"5w1h2ex input: {qa_5w1h2ex_path}", file=sys.stderr)
    print(f"strictcot4 input: {qa_strictcot4_path}", file=sys.stderr)
    print(f"Necessary-knowledge summary output: {out_path}\n", file=sys.stderr)


if __name__ == "__main__":
    main()