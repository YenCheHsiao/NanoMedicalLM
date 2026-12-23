#!/usr/bin/env python3
"""
Allocate each (item, page) from:
  JSON_Processed_index/history_merged_filled.json
into the most specific TOC section from:
  history_toc.json

Rules:
- If an item has pages across different sections, it will be duplicated (one row per page).
- If a page is 0, skip it.
- Output is a flat JSON array sorted ascending by item (case-insensitive), then by page.
- If a page cannot be mapped to any TOC section, keep unit/chapter/section fields as None.
"""

import json
from pathlib import Path
from bisect import bisect_right
from typing import Any, Dict, List, Optional, Tuple

INDEX_PATH = Path(r"JSON_Processed_index\history_1_merged.json")
TOC_PATH = Path("history_1_toc.json")
OUT_PATH = Path("history_1_index_allocated.json")

def load_json(path: Path) -> Any:
    data = path.read_bytes()

    # Try common encodings in a safe order
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return json.loads(data.decode(enc))
        except UnicodeDecodeError:
            continue

    # Last resort: replace bad bytes so you can at least locate the issue
    return json.loads(data.decode("utf-8", errors="replace"))


def merge_same_start_sections(intervals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    If multiple intervals have the same 'start' page, merge their section names:
      "Sec A" + "Sec B" -> "Sec A and Sec B"
    Keeps the earliest end among them (safer, prevents overlap beyond the earliest boundary).
    """
    if not intervals:
        return intervals

    merged: List[Dict[str, Any]] = []
    i = 0
    while i < len(intervals):
        cur = intervals[i]
        start = cur["start"]

        same = [cur]
        j = i + 1
        while j < len(intervals) and intervals[j]["start"] == start:
            same.append(intervals[j])
            j += 1

        if len(same) == 1:
            merged.append(cur)
        else:
            # merge section names in original order
            sec_names = [s.get("section") for s in same if s.get("section")]
            sec_names = [n for n in sec_names if n]  # drop None/empty

            merged_section = " and ".join(sec_names) if sec_names else None

            # Use the largest end so the merged interval still covers the shared start page.
            # If any end is None (open-ended), the merged end should be None.
            ends_raw = [s.get("end") for s in same]
            if any(e is None for e in ends_raw):
                merged_end = None
            else:
                merged_end = max(int(e) for e in ends_raw)
            if merged_end is not None and merged_end < start:
                merged_end = start

            base = dict(cur)
            base["section"] = merged_section
            base["end"] = merged_end
            merged.append(base)

        i = j

    # ensure sorted by start
    merged.sort(key=lambda x: x["start"])
    return merged


def flatten_toc_sections(toc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Build a list of section intervals:
      start <= page <= end (end can be None meaning open-ended)
    Each interval contains metadata: unit, chapter, titles, etc.
    """
    # Collect chapters globally with their start pages so we can compute chapter ends.
    chapters_global: List[Dict[str, Any]] = []

    for unit_key, unit_obj in toc.items():
        unit_title = unit_obj.get("title", "")
        for ch in unit_obj.get("chapters", []):
            ch_page = ch.get("page")
            if ch_page is None:
                # If still None, we can't place it reliably; skip for interval construction.
                continue
            chapters_global.append({
                "unit": unit_key,
                "unit_title": unit_title,
                "chapter": ch.get("chapter"),
                "chapter_title": ch.get("title"),
                "chapter_page": int(ch_page),
                "sections": ch.get("sections", []),
            })

    # Sort chapters by chapter start page
    chapters_global.sort(key=lambda x: x["chapter_page"])

    # Compute chapter end pages using next chapter start - 1
    for i, ch in enumerate(chapters_global):
        if i + 1 < len(chapters_global):
            ch["chapter_end"] = chapters_global[i + 1]["chapter_page"] - 1
        else:
            ch["chapter_end"] = None  # open-ended at end of book

    # Build section intervals within each chapter
    intervals: List[Dict[str, Any]] = []
    for ch in chapters_global:
        sections = ch["sections"] or []
        # sort sections by page
        sections_sorted = sorted(
            [s for s in sections if s.get("page") is not None],
            key=lambda s: int(s["page"])
        )

        if not sections_sorted:
            continue

        for j, sec in enumerate(sections_sorted):
            sec_start = int(sec["page"])

            # section end is min(next section start-1, chapter_end)
            if j + 1 < len(sections_sorted):
                next_start = int(sections_sorted[j + 1]["page"])
                # If next section has the same start page, don't create an invalid end (< start).
                sec_end = next_start - 1
                if sec_end < sec_start:
                    sec_end = sec_start
            else:
                sec_end = ch["chapter_end"]

            # If chapter_end exists, cap sec_end to chapter_end
            if ch["chapter_end"] is not None:
                if sec_end is None:
                    sec_end = ch["chapter_end"]
                else:
                    sec_end = min(sec_end, ch["chapter_end"])

            intervals.append({
                "start": sec_start,
                "end": sec_end,  # None means open-ended
                "unit": ch["unit"],
                "unit_title": ch["unit_title"],
                "chapter": ch["chapter"],
                "chapter_title": ch["chapter_title"],
                "chapter_page": ch["chapter_page"],
                "section": sec.get("title"),
                "section_page_start": sec_start,
            })

    # Sort by start for binary-search lookup
    intervals.sort(key=lambda x: x["start"])
    intervals = merge_same_start_sections(intervals)
    return intervals

def find_interval(intervals: List[Dict[str, Any]], page: int) -> Optional[Dict[str, Any]]:
    """
    Find the interval whose start <= page <= end (or end is None).
    Uses binary search on interval starts, then checks candidates backward if needed.
    """
    starts = [it["start"] for it in intervals]
    idx = bisect_right(starts, page) - 1
    if idx < 0:
        return None

    # Usually the last interval with start<=page is correct. Check it.
    cand = intervals[idx]
    if (cand["end"] is None) or (page <= cand["end"]):
        return cand

    # Rare overlap/ordering edge case: scan backward a bit
    for k in range(idx - 1, max(-1, idx - 10), -1):
        cand2 = intervals[k]
        if cand2["start"] <= page and ((cand2["end"] is None) or (page <= cand2["end"])):
            return cand2

    return None

def main():
    index_data = load_json(INDEX_PATH)   # list of {"item":..., "pages":[...]}
    toc = load_json(TOC_PATH)

    intervals = flatten_toc_sections(toc)

    out_rows: List[Dict[str, Any]] = []

    for entry in index_data:
        item = entry.get("item")
        pages = entry.get("pages", [])
        if not item or not isinstance(pages, list):
            continue

        for p in pages:
            try:
                page = int(p)
            except Exception:
                continue

            if page == 0:
                continue

            hit = find_interval(intervals, page)

            if hit is None:
                out_rows.append({
                    "item": item,
                    "page": page,
                    "unit": None,
                    "chapter": None,
                    "chapter_title": None,
                    "section": None,
                    "section_page_start": None
                })
            else:
                out_rows.append({
                    "item": item,
                    "page": page,
                    "unit": hit["unit"],
                    "chapter": hit["chapter"],
                    "chapter_title": hit["chapter_title"],
                    "section": hit["section"],
                    "section_page_start": hit["section_page_start"]
                })

    # Sort ascending by item (case-insensitive), then by page, then by section name
    out_rows.sort(key=lambda r: (r["page"], str(r["item"]).casefold()))

    # Show a preview (first 30 rows) so you can verify format quickly
    preview = out_rows[:30]
    print("=== Preview (first 30 rows) ===")
    print(json.dumps(preview, indent=2, ensure_ascii=False))

    # Write full output
    OUT_PATH.write_text(json.dumps(out_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n✅ Wrote {len(out_rows)} rows to: {OUT_PATH}")

if __name__ == "__main__":
    main()
