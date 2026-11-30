#!/usr/bin/env python3
"""
Step 3: Zero-LLM Wikipedia Article Title Link Injection (`WikiTitleLinker`)

Extracts exact-boundary matches of valid Wikipedia article titles from Pass-1 top-3
chunk texts using a fast pure-Python 2-char prefix index (zero external dependencies)
with strict false-positive guards:
  1. Title length >= 3 (excluding disambiguation suffix like ` (映画)`), pure digits/dates dropped.
  2. Generic/stop titles & high Document-Frequency titles (`--max_doc_freq 300` over corpus) excluded.
  3. Script-boundary check (Kanji/Katakana/ASCII boundaries) + `『...』`/`「...」` bracket bonus.
  4. Excludes titles already present in the question or Pass-1 top-5 chunk titles.
  5. Injects up to `max_inject=4` distinct lead `chunk_id`s into the Pass-2 dual-reranker pool
     (never bypassing the rerankers!).

CLI modes:
  --self_test             Run unit tests (boundary checks, stop-title filtering, injection).
  --eval_jsonl ...        Measure candidate recall rescue on rag_eval_1200.jsonl using saved features.
  --print_notebook_snippet Print self-contained code block for `rag_baseline_phase5_hf.ipynb` [step5.1].

Compliance (Rule 6.2): Never prints or logs raw QA text.
"""

import argparse
from collections import Counter, defaultdict
import glob
import gzip
import json
import os
import random
import re
import time
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


GENERIC_STOP_TITLES: Set[str] = {
    "日本", "アメリカ", "アメリカ合衆国", "イギリス", "フランス", "ドイツ", "中国", "韓国",
    "東京", "東京都", "大阪", "京都", "北海道", "沖縄", "世界", "ヨーロッパ", "アジア",
    "歴史", "概要", "一覧", "登場人物", "関連項目", "参考文献", "外部リンク", "脚注",
    "テレビ", "テレビドラマ", "映画", "アニメ", "漫画", "小説", "音楽", "アルバム",
    "シングル", "楽曲", "人物", "企業", "大学", "学校", "鉄道", "神社", "寺院",
    "昭和", "平成", "令和", "明治", "大正", "江戸時代", "戦国時代", "第二次世界大戦",
    "日本語", "英語", "言語", "科学", "技術", "政治", "経済", "文化", "スポーツ",
    "野球", "サッカー", "音楽家", "俳優", "女優", "声優", "作家", "政治家", "選手",
}

_DATE_OR_NUM_RE = re.compile(r"^[\d０-９一二三四五六七八九十百千万億兆.,年月日世紀回番代位第]+$")
_DISAMBIG_RE = re.compile(r"\s*[（\(][^（\(\)）]{1,20}[）\)]$")


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").strip()


def _char_script(ch: str) -> str:
    if not ch:
        return "O"
    cp = ord(ch)
    if (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or ch == "々":
        return "K"  # Kanji
    if (0x30A1 <= cp <= 0x30FA) or ch == "ー":
        return "C"  # Katakana
    if ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ("0" <= ch <= "9"):
        return "A"  # ASCII alnum
    return "O"


def _has_clean_boundary(text: str, start: int, end: int) -> bool:
    """Reject matches embedded inside a longer word of the same script (unless quoted)."""
    prev_ch = text[start - 1] if start > 0 else ""
    next_ch = text[end] if end < len(text) else ""
    if prev_ch in ("『", "「", "《") and next_ch in ("』", "」", "》"):
        return True
    first_sc = _char_script(text[start])
    last_sc = _char_script(text[end - 1])
    if first_sc in ("K", "C", "A") and _char_script(prev_ch) == first_sc:
        return False
    if last_sc in ("K", "C", "A") and _char_script(next_ch) == last_sc:
        return False
    return True


def is_valid_link_title(raw_title: str, min_len: int = 3) -> Tuple[bool, str]:
    t = _normalize(raw_title)
    if not t:
        return False, ""
    base = _DISAMBIG_RE.sub("", t).strip()
    if not base:
        base = t
    if len(base) < min_len or len(base) > 36:
        return False, ""
    if t in GENERIC_STOP_TITLES or base in GENERIC_STOP_TITLES:
        return False, ""
    if _DATE_OR_NUM_RE.match(base):
        return False, ""
    # Skip pure hiragana short strings
    if all(0x3040 <= ord(c) <= 0x309F for c in base) and len(base) < 5:
        return False, ""
    return True, base


class WikiTitleLinker:
    """Fast pure-Python Wikipedia article title linker with DF + boundary guards."""

    def __init__(
        self,
        title_to_lead_cid: Dict[str, int],
        min_title_len: int = 3,
    ) -> None:
        self.title_to_lead_cid: Dict[str, int] = dict(title_to_lead_cid)
        self.min_title_len = min_title_len
        self.prefix_index: Dict[str, List[str]] = defaultdict(list)
        for t in self.title_to_lead_cid:
            if len(t) >= min_title_len:
                self.prefix_index[t[:2]].append(t)
        # Sort longest first so greedy match prefers fuller titles (e.g. "東京大学" over "東京")
        for pfx in self.prefix_index:
            self.prefix_index[pfx].sort(key=len, reverse=True)

    @classmethod
    def from_chunks_dir(
        cls,
        chunks_dir: str,
        min_title_len: int = 3,
        max_doc_freq: int = 300,
        df_sample_chunks: int = 40000,
        seed: int = 42,
    ) -> Tuple["WikiTitleLinker", Dict[str, Any]]:
        t0 = time.time()
        files = sorted(glob.glob(os.path.join(chunks_dir, "chunks-*.jsonl")))
        if not files:
            raise FileNotFoundError(f"No chunks-*.jsonl under {chunks_dir}")

        lead_map: Dict[str, Tuple[int, int]] = {}  # clean_title -> (priority, cid), priority 0 if section_heading None else 1
        all_texts_sample: List[str] = []
        rng = random.Random(seed)
        total_chunks = 0

        for fp in files:
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    total_chunks += 1
                    cid = int(obj["chunk_id"])
                    raw_title = obj.get("title") or ""
                    ok, base = is_valid_link_title(raw_title, min_len=min_title_len)
                    if ok:
                        prio = 0 if not obj.get("section_heading") else 1
                        prev = lead_map.get(base)
                        if prev is None or (prio, cid) < prev:
                            lead_map[base] = (prio, cid)
                    if len(all_texts_sample) < df_sample_chunks:
                        all_texts_sample.append(_normalize(obj.get("text") or ""))
                    else:
                        j = rng.randrange(total_chunks)
                        if j < df_sample_chunks:
                            all_texts_sample[j] = _normalize(obj.get("text") or "")

        cand_titles = {t: cid for t, (_, cid) in lead_map.items()}
        linker_pre = cls(cand_titles, min_title_len=min_title_len)

        # Estimate corpus DF on sampled chunks and drop overly generic titles
        df_counts: Counter = Counter()
        for txt in all_texts_sample:
            for t in linker_pre.find_titles_in_text(txt, max_hits=30):
                df_counts[t] += 1

        # Scale threshold to sample size (if total_chunks=1M, sample=40k => scale=25)
        scale = max(1.0, total_chunks / max(1, len(all_texts_sample)))
        sample_cap = max(3, int(max_doc_freq / scale))
        filtered_titles = {
            t: cid for t, cid in cand_titles.items() if df_counts.get(t, 0) <= sample_cap
        }
        final_linker = cls(filtered_titles, min_title_len=min_title_len)
        stats = {
            "total_chunks": total_chunks,
            "raw_valid_titles": len(cand_titles),
            "df_filtered_out": len(cand_titles) - len(filtered_titles),
            "final_titles": len(filtered_titles),
            "df_sample_chunks": len(all_texts_sample),
            "sample_cap": sample_cap,
            "build_sec": round(time.time() - t0, 2),
        }
        return final_linker, stats

    def find_titles_in_text(self, text: str, max_hits: int = 20) -> List[str]:
        norm = _normalize(text)
        n = len(norm)
        if n < self.min_title_len:
            return []
        hits: List[str] = []
        seen: Set[str] = set()
        i = 0
        while i <= n - self.min_title_len:
            cands = self.prefix_index.get(norm[i : i + 2])
            matched_t: Optional[str] = None
            if cands:
                for t in cands:
                    end = i + len(t)
                    if end <= n and norm[i:end] == t and _has_clean_boundary(norm, i, end):
                        matched_t = t
                        break
            if matched_t is not None:
                if matched_t not in seen:
                    seen.add(matched_t)
                    hits.append(matched_t)
                    if len(hits) >= max_hits:
                        break
                i += len(matched_t)
            else:
                i += 1
        return hits

    def extract_linked_cids(
        self,
        question: str,
        pass1_top_chunks: Sequence[Dict[str, Any]],
        pass1_exclude_titles: Optional[Sequence[str]] = None,
        existing_cids: Optional[Set[int]] = None,
        max_inject: int = 4,
    ) -> List[int]:
        q_norm = _normalize(question)
        excl_titles: Set[str] = set()
        for t in (pass1_exclude_titles or []):
            nt = _DISAMBIG_RE.sub("", _normalize(t)).strip()
            if nt:
                excl_titles.add(nt)
        for ch in pass1_top_chunks:
            nt = _DISAMBIG_RE.sub("", _normalize(ch.get("title") or "")).strip()
            if nt:
                excl_titles.add(nt)

        seen_cids = set(existing_cids or ())
        out_cids: List[int] = []
        for ch in pass1_top_chunks:
            hits = self.find_titles_in_text(ch.get("text") or "", max_hits=15)
            for t in hits:
                if t in excl_titles or t in q_norm:
                    continue
                cid = self.title_to_lead_cid.get(t)
                if cid is not None and cid not in seen_cids:
                    seen_cids.add(cid)
                    out_cids.append(cid)
                    if len(out_cids) >= max_inject:
                        return out_cids
        return out_cids


NOTEBOOK_SNIPPET = r'''
# === Step 3: Zero-LLM Wikipedia Article Title Link Injection (paste into [step5.1 pipeline]) ===
import unicodedata as _ud

_WTL_STOP_TITLES = {
    "日本", "アメリカ", "アメリカ合衆国", "イギリス", "フランス", "ドイツ", "中国", "韓国",
    "東京", "東京都", "大阪", "京都", "北海道", "沖縄", "世界", "ヨーロッパ", "アジア",
    "歴史", "概要", "一覧", "登場人物", "関連項目", "参考文献", "外部リンク", "脚注",
    "テレビ", "テレビドラマ", "映画", "アニメ", "漫画", "小説", "音楽", "アルバム",
    "シングル", "楽曲", "人物", "企業", "大学", "学校", "鉄道", "神社", "寺院",
    "昭和", "平成", "令和", "明治", "大正", "江戸時代", "戦国時代", "第二次世界大戦",
}
_WTL_NUM_RE = _re.compile(r"^[\d０-９一二三四五六七八九十百千万億兆.,年月日世紀回番代位第]+$")
_WTL_DISAMBIG_RE = _re.compile(r"\s*[（\(][^（\(\)）]{1,20}[）\)]$")

def _wtl_norm(s):
    return _ud.normalize("NFKC", s or "").strip()

def _wtl_script(ch):
    if not ch:
        return "O"
    cp = ord(ch)
    if (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or ch == "々":
        return "K"
    if (0x30A1 <= cp <= 0x30FA) or ch == "ー":
        return "C"
    if ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ("0" <= ch <= "9"):
        return "A"
    return "O"

def _wtl_clean_boundary(text, s, e):
    p = text[s - 1] if s > 0 else ""
    nx = text[e] if e < len(text) else ""
    if p in ("『", "「", "《") and nx in ("』", "」", "》"):
        return True
    fsc, lsc = _wtl_script(text[s]), _wtl_script(text[e - 1])
    if fsc in ("K", "C", "A") and _wtl_script(p) == fsc:
        return False
    if lsc in ("K", "C", "A") and _wtl_script(nx) == lsc:
        return False
    return True

def build_wiki_title_linker(chunks_dir, max_doc_freq=300):
    import glob as _glob, random as _rand
    from collections import Counter as _Ctr, defaultdict as _dd
    lead_map, sample_texts, rng, total = {}, [], _rand.Random(42), 0
    for fp in sorted(_glob.glob(os.path.join(chunks_dir, "chunks-*.jsonl"))):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                total += 1
                cid = int(obj["chunk_id"])
                base = _WTL_DISAMBIG_RE.sub("", _wtl_norm(obj.get("title") or "")).strip()
                if 3 <= len(base) <= 36 and base not in _WTL_STOP_TITLES and not _WTL_NUM_RE.match(base):
                    if not (all(0x3040 <= ord(c) <= 0x309F for c in base) and len(base) < 5):
                        prio = 0 if not obj.get("section_heading") else 1
                        prev = lead_map.get(base)
                        if prev is None or (prio, cid) < prev:
                            lead_map[base] = (prio, cid)
                if len(sample_texts) < 40000:
                    sample_texts.append(_wtl_norm(obj.get("text") or ""))
                else:
                    j = rng.randrange(total)
                    if j < 40000:
                        sample_texts[j] = _wtl_norm(obj.get("text") or "")
    pfx = _dd(list)
    for t in lead_map:
        pfx[t[:2]].append(t)
    for k in pfx:
        pfx[k].sort(key=len, reverse=True)
    df = _Ctr()
    for txt in sample_texts:
        i, n = 0, len(txt)
        while i <= n - 3:
            m = None
            for t in pfx.get(txt[i:i+2], ()):
                e = i + len(t)
                if e <= n and txt[i:e] == t and _wtl_clean_boundary(txt, i, e):
                    m = t; break
            if m:
                df[m] += 1; i += len(m)
            else:
                i += 1
    cap = max(3, int(max_doc_freq / max(1.0, total / max(1, len(sample_texts)))))
    filtered_pfx = _dd(list)
    title_to_cid = {}
    for t, (_, cid) in lead_map.items():
        if df.get(t, 0) <= cap:
            title_to_cid[t] = cid
            filtered_pfx[t[:2]].append(t)
    for k in filtered_pfx:
        filtered_pfx[k].sort(key=len, reverse=True)
    print(f"[WikiTitleLinker] Loaded {len(title_to_cid):,} linkable titles (df_cap={cap})", flush=True)
    return title_to_cid, filtered_pfx

def inject_title_links(question, top5_chunks, title_to_cid, pfx, existing_cids, max_inject=4):
    qn = _wtl_norm(question)
    excl = {_WTL_DISAMBIG_RE.sub("", _wtl_norm(c.get("title") or "")).strip() for c in top5_chunks}
    seen, out = set(existing_cids), []
    for ch in top5_chunks[:3]:
        txt = _wtl_norm(ch.get("text") or "")
        i, n = 0, len(txt)
        while i <= n - 3:
            m = None
            for t in pfx.get(txt[i:i+2], ()):
                e = i + len(t)
                if e <= n and txt[i:e] == t and _wtl_clean_boundary(txt, i, e):
                    m = t; break
            if m:
                if m not in excl and m not in qn:
                    cid = title_to_cid.get(m)
                    if cid is not None and cid not in seen:
                        seen.add(cid); out.append(cid)
                        if len(out) >= max_inject:
                            return out
                i += len(m)
            else:
                i += 1
    return out

# Usage inside run_phase5_retrieval_pipeline:
#   WTL_MAP, WTL_PFX = build_wiki_title_linker(CHUNKS_DIR)
#   Then for each active q, append inject_title_links(q["question"], [chunk_map[c] for c in top5], WTL_MAP, WTL_PFX, set(cands))
#   to p2_cands[qid] BEFORE Pass-2 reranker runs, and fetch missing cids into chunk_map via get_chunks(...)!
'''.strip()


def run_eval_rescue(args: argparse.Namespace) -> None:
    chunks_dir = os.path.join(args.local_data, "data", "chunks")
    linker, stats = WikiTitleLinker.from_chunks_dir(
        chunks_dir, min_title_len=args.min_title_len, max_doc_freq=args.max_doc_freq
    )
    print(f"[WikiTitleLinker] Built: {stats}", flush=True)

    eval_items = {}
    with open(args.eval_jsonl, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                o = json.loads(line)
                eval_items[o["q_id"]] = o

    rows_by_qid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    open_fn = gzip.open if args.features_gz.endswith(".gz") else open
    with open_fn(args.features_gz, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows_by_qid[r["q_id"]].append(r)

    needed_cids: Set[int] = set()
    top5_by_qid: Dict[str, List[int]] = {}
    pool_by_qid: Dict[str, Set[int]] = {}
    for qid, rows in rows_by_qid.items():
        # Rank Pass-1 candidates by 0.55*ruri_z + 0.45*bge_z
        p1_sorted = sorted(
            rows,
            key=lambda r: -(0.55 * float(r["p1_rerank_ruri_z"]) + 0.45 * float(r["p1_rerank_bge_z"])),
        )
        top5_cids = [int(r["chunk_id"]) for r in p1_sorted[:5]]
        top5_by_qid[qid] = top5_cids
        pool_by_qid[qid] = {int(r["chunk_id"]) for r in rows}
        needed_cids.update(top5_cids)

    chunk_map: Dict[int, Dict[str, Any]] = {}
    for fp in sorted(glob.glob(os.path.join(chunks_dir, "chunks-*.jsonl"))):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    o = json.loads(line)
                    cid = int(o["chunk_id"])
                    if cid in needed_cids:
                        chunk_map[cid] = o

    rescue_stats: Dict[str, Counter] = defaultdict(Counter)
    for qid, it in eval_items.items():
        if qid not in top5_by_qid:
            continue
        qt = it["q_type"]
        supp = set(int(c) for c in it["supporting_chunk_ids"])
        prim = int(it["primary_chunk_id"])
        pool = pool_by_qid[qid]

        missing_before = supp - pool
        t5_chunks = [chunk_map[c] for c in top5_by_qid[qid] if c in chunk_map]
        injected = linker.extract_linked_cids(
            it["question"], t5_chunks[:3],
            pass1_exclude_titles=[c.get("title", "") for c in t5_chunks],
            existing_cids=set(top5_by_qid[qid]),
            max_inject=args.max_inject,
        )
        new_pool = pool | set(injected)
        missing_after = supp - new_pool

        for grp in ("overall", qt):
            rescue_stats[grp]["n"] += 1
            rescue_stats[grp]["injected_sum"] += len(injected)
            if not missing_before:
                rescue_stats[grp]["both_in_pool_before"] += 1
            if not missing_after:
                rescue_stats[grp]["both_in_pool_after"] += 1
            if missing_before and not missing_after:
                rescue_stats[grp]["rescued_full"] += 1
            if prim not in pool and prim in new_pool:
                rescue_stats[grp]["rescued_prim"] += 1

    print("\n================ WikiTitleLinker Candidate Rescue Report ================", flush=True)
    for grp, st in sorted(rescue_stats.items()):
        n = st["n"]
        print(
            f"  {grp:22s} (n={n:4d}) | both_pool: {st['both_in_pool_before']/n:.4f} -> {st['both_in_pool_after']/n:.4f} "
            f"| rescued_full={st['rescued_full']} rescued_prim={st['rescued_prim']} avg_inj={st['injected_sum']/n:.2f}",
            flush=True,
        )


def run_self_test() -> None:
    titles = {
        "プロスペル・メリメ": 500276,
        "東京都": 1001,
        "京都": 1002,
        "カルメン": 101337,
    }
    linker = WikiTitleLinker(titles, min_title_len=3)
    # Check boundary check: "新東京都庁" should NOT match "東京都"
    assert "東京都" not in linker.find_titles_in_text("新東京都庁に勤務している。")
    # Exact/bracket match SHOULD trigger
    hits = linker.find_titles_in_text("1845年に発表した『カルメン』の作者はプロスペル・メリメである。")
    assert "カルメン" in hits and "プロスペル・メリメ" in hits
    # Question/Top-1 exclusion test
    inj = linker.extract_linked_cids(
        question="1845年に『カルメン』を発表した作家の代表作は？",
        pass1_top_chunks=[{"title": "カルメン", "text": "作者はプロスペル・メリメであり、東京都でも有名。"}],
        max_inject=4,
    )
    assert 500276 in inj and 101337 not in inj and 1001 in inj
    print("WIKI_TITLE_LINKER_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3: Zero-LLM Wikipedia Article Title Linker")
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument("--eval_jsonl", default="")
    parser.add_argument("--features_gz", default="")
    parser.add_argument("--min_title_len", type=int, default=3)
    parser.add_argument("--max_doc_freq", type=int, default=300)
    parser.add_argument("--max_inject", type=int, default=4)
    parser.add_argument("--print_notebook_snippet", action="store_true")
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.print_notebook_snippet:
        print(NOTEBOOK_SNIPPET)
        return
    if args.eval_jsonl and args.features_gz:
        run_eval_rescue(args)
        return
    parser.print_help()


if __name__ == "__main__":
    main()
