#!/usr/bin/env python3
"""
Allocate each (item, page) from:
  JSON_Processed_index/pathology_merged_filled.json
into the most specific TOC section from:
  pathology_toc.json

Pathology-specific notes:
- The TOC is chapter-based (no "unit" objects required). Each chapter has:
    {"chapter": int, "title": str, "page": int, "sections": [{"title": str, "page": int}, ...]}
- Pages in the index that are TOC pages should be removed (here: 1..645 inclusive),
  because the book's "Index" begins at 645 (so TOC content ends at 645).
  (If you want a different cutoff, change TOC_LAST_PAGE.)

Rules:
- If an item has pages across different sections, it will be duplicated (one row per page).
- If a page is 0, skip it.
- If a page is within TOC pages (<= TOC_LAST_PAGE), skip it.
- Output is a flat JSON array sorted by page, then item (case-insensitive).
- If a page cannot be mapped to any TOC section, chapter/section fields are None.
"""

import json
from pathlib import Path
from bisect import bisect_right
from typing import Any, Dict, List, Optional

INDEX_PATH = Path(r"JSON_Processed_index\philosophy_merged.json")
TOC_PATH = Path("philosophy_toc.json")
OUT_PATH = Path("philosophy_index_allocated.json")

# Remove index entries that point into the TOC pages (the main text).
# From your TOC: "Index 403" => content pages are <= 403.
INDEX_START_PAGE = 403  # "Index 403" => index pages are 403+
CONTENT_LAST_PAGE = INDEX_START_PAGE - 1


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
    End rule:
      - If any end is None => merged end is None
      - Else merged end is max(end) so the start page remains covered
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
            sec_names = [s.get("section") for s in same if s.get("section")]
            sec_names = [n for n in sec_names if n]
            merged_section = " and ".join(sec_names) if sec_names else None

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

    merged.sort(key=lambda x: x["start"])
    return merged


def flatten_toc_sections(toc_chapters: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Build a list of section intervals:
      start <= page <= end (end can be None meaning open-ended)

    Each interval contains:
      chapter, chapter_title, chapter_page, section, section_page_start
    """
    chapters = []
    for ch in toc_chapters:
        ch_page = ch.get("page")
        if ch_page is None:
            continue
        chapters.append({
            "chapter": int(ch.get("chapter")) if ch.get("chapter") is not None else None,
            "chapter_title": ch.get("title"),
            "chapter_page": int(ch_page),
            "sections": ch.get("sections", []),
        })

    chapters.sort(key=lambda x: x["chapter_page"])

    for i, ch in enumerate(chapters):
        if i + 1 < len(chapters):
            ch_end = chapters[i + 1]["chapter_page"] - 1
        else:
            # Do NOT let the last chapter run into the Index pages
            ch_end = CONTENT_LAST_PAGE
    
        # Cap any chapter end to the last content page (safety)
        if ch_end is not None:
            ch_end = min(ch_end, CONTENT_LAST_PAGE)
    
        ch["chapter_end"] = ch_end


    intervals: List[Dict[str, Any]] = []

    for ch in chapters:
        sections = ch["sections"] or []
        sections_sorted = sorted(
            [s for s in sections if s.get("page") is not None],
            key=lambda s: int(s["page"])
        )

        if not sections_sorted:
            # If a chapter has no sections, you could still cover the whole chapter as chapter-only:
            intervals.append({
                "start": int(ch["chapter_page"]),
                "end": int(ch["chapter_end"]) if ch["chapter_end"] is not None else None,
                "chapter": ch["chapter"],
                "chapter_title": ch["chapter_title"],
                "chapter_page": ch["chapter_page"],
                "section": None,
                "section_page_start": None,
            })
            continue

        # 1) chapter-only gap: chapter start -> first section start - 1 (section stays null)
        first_sec_start = int(sections_sorted[0]["page"])
        ch_start = int(ch["chapter_page"])

        if ch_start < first_sec_start:
            ch_end_for_intro = first_sec_start - 1
            if ch["chapter_end"] is not None:
                ch_end_for_intro = min(ch_end_for_intro, int(ch["chapter_end"]))

            if ch_end_for_intro >= ch_start:
                intervals.append({
                    "start": ch_start,
                    "end": ch_end_for_intro,
                    "chapter": ch["chapter"],
                    "chapter_title": ch["chapter_title"],
                    "chapter_page": ch["chapter_page"],
                    "section": None,
                    "section_page_start": None,
                })

        # 2) normal section intervals: each section start -> next section start - 1
        for j, sec in enumerate(sections_sorted):
            sec_start = int(sec["page"])

            if j + 1 < len(sections_sorted):
                next_start = int(sections_sorted[j + 1]["page"])
                sec_end = next_start - 1
                if sec_end < sec_start:
                    sec_end = sec_start
            else:
                sec_end = ch["chapter_end"]

            if ch["chapter_end"] is not None:
                if sec_end is None:
                    sec_end = ch["chapter_end"]
                else:
                    sec_end = min(sec_end, ch["chapter_end"])

            intervals.append({
                "start": sec_start,
                "end": sec_end,
                "chapter": ch["chapter"],
                "chapter_title": ch["chapter_title"],
                "chapter_page": ch["chapter_page"],
                "section": sec.get("title"),
                "section_page_start": sec_start,
            })



    intervals.sort(key=lambda x: x["start"])
    intervals = merge_same_start_sections(intervals)
    return intervals


def find_interval(intervals: List[Dict[str, Any]], page: int) -> Optional[Dict[str, Any]]:
    """
    Find interval whose start <= page <= end (or end is None).
    Uses binary search on starts.
    """
    if not intervals:
        return None

    starts = [it["start"] for it in intervals]
    idx = bisect_right(starts, page) - 1
    if idx < 0:
        return None

    cand = intervals[idx]
    if (cand["end"] is None) or (page <= cand["end"]):
        return cand

    # rare edge: scan backward a little
    for k in range(idx - 1, max(-1, idx - 10), -1):
        cand2 = intervals[k]
        if cand2["start"] <= page and ((cand2["end"] is None) or (page <= cand2["end"])):
            return cand2

    return None


def main():
    index_data = load_json(INDEX_PATH)  # list of {"item":..., "pages":[...]}
    toc_chapters = load_json(TOC_PATH)  # list of chapter dicts

    if not isinstance(toc_chapters, list):
        raise ValueError("pathology_toc.json must be a JSON list of chapters")

    intervals = flatten_toc_sections(toc_chapters)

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

            # Skip index pages
            if page >= INDEX_START_PAGE:
                continue

            hit = find_interval(intervals, page)

            if hit is None:
                out_rows.append({
                    "item": item,
                    "page": page,
                    "chapter": None,
                    "chapter_title": None,
                    "section": None,
                    "section_page_start": None,
                })
            else:
                out_rows.append({
                    "item": item,
                    "page": page,
                    "chapter": hit["chapter"],
                    "chapter_title": hit["chapter_title"],
                    "section": hit["section"],
                    "section_page_start": hit["section_page_start"],
                })

    # Sort by page then item (case-insensitive)
    out_rows.sort(key=lambda r: (r["page"], str(r["item"]).casefold()))

    # Preview
    print("=== Preview (first 30 rows) ===")
    print(json.dumps(out_rows[:30], indent=2, ensure_ascii=False))

    OUT_PATH.write_text(json.dumps(out_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n✅ Wrote {len(out_rows)} rows to: {OUT_PATH}")


if __name__ == "__main__":
    main()
