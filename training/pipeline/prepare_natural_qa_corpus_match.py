#!/usr/bin/env python3
"""
Step 0 & Step 6: Strict Corpus-Matched Human Natural QA + Rule-Linked Comparison Builder

Policy (strictly enforced):
  - ONLY uses human-authored permitted datasets: `JSQuAD`, `JaQuAD`, `JEMHopQA`.
  - Explicitly EXCLUDES `cl-nagoya/auto-wiki-qa` and `cl-nagoya/auto-wiki-qa-nemotron`
    due to empirical degradation verified in Phase 1b/1c.
  - Performs strict matching against the distributed Wikipedia corpus (`chunks-*.jsonl`):
      1. Exact article title match in the 49,043 distributed articles.
      2. Paragraph character 3-gram Jaccard >= threshold (or exact evidence match) + strict
         answer substring match in the target chunk.
      3. Decontextualization filter (rejects ambiguous pronouns / non-interrogatives /
         questions missing the subject entity) so questions are genuinely retrievable from 1M chunks.
      4. For JEMHopQA: requires `time_dependent == False` and BOTH derivation titles present
         in the distributed corpus, locating matching chunk_ids via derivation values.
  - Builds rule-linked non-date numeric comparisons & YES/NO comparisons (Q&A #57 compliant)
    from verified corpus chunks/single-hop facts, resolving the 97.2% date-comparison skew.
  - Guarantees ZERO title overlap between `eval_natural_core.jsonl` + `rag_eval_1200.jsonl`
    and `train_natural_qa_extra.jsonl`.

Compliance (Rule 6.2): Never prints or logs raw QA text.
"""

import argparse
from collections import Counter, defaultdict
import glob
import hashlib
import json
import os
import random
import re
import time
import unicodedata
import urllib.request
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


JSQUAD_TRAIN_URL = "https://raw.githubusercontent.com/yahoojapan/JGLUE/main/datasets/jsquad-v1.3/train-v1.3.json"
JSQUAD_VALID_URL = "https://raw.githubusercontent.com/yahoojapan/JGLUE/main/datasets/jsquad-v1.3/valid-v1.3.json"
JAQUAD_ZIP_URL = "https://github.com/SkelterLabsInc/JaQuAD/archive/refs/heads/main.zip"
JEMHOPQA_TRAIN_URLS = [
    "https://raw.githubusercontent.com/aiishii/JEMHopQA/main/corpus/train.json",
    "https://raw.githubusercontent.com/aiishii/JEMHopQA/main/corpus_ver1.2/train.json",
    "https://raw.githubusercontent.com/aiishii/JEMHopQA/master/corpus/train.json",
]
JEMHOPQA_DEV_URLS = [
    "https://raw.githubusercontent.com/aiishii/JEMHopQA/main/corpus/dev.json",
    "https://raw.githubusercontent.com/aiishii/JEMHopQA/main/corpus_ver1.2/dev.json",
    "https://raw.githubusercontent.com/aiishii/JEMHopQA/master/corpus/dev.json",
]

_DISAMBIG_RE = re.compile(r"\s*[（\(][^（\(\)）]{1,24}[）\)]$")
_PRONOUN_RE = re.compile(
    r"(?:^(?:この|その|あの)|(?:この|その|あの)(?:記事|文|人物|作品|出来事|都市|場所|会社|組織|国|地域|曲|映画|小説|時代|施設|学校|大学|大会|試合|事件|企業|バンド|アニメ|漫画|番組|制度|法律)|同記事|本文中|上記の)"
)
_INTERROGATIVE_RE = re.compile(r"(?:[?？]$|何|誰|いつ|どこ|どう|なぜ|どの|どれ|どちら|いくら|いくつ|でしょうか|ますか|ですか)")
_ENTITY_SPAN_RE = re.compile(r"[一-龥々]{3,}|[ァ-ヴー]{3,}|[A-Za-z0-9][A-Za-z0-9\s\-]{2,}")


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    return unicodedata.normalize("NFKC", str(text)).strip().replace("\r\n", "\n").replace("\r", "\n")


def clean_title(raw: str) -> str:
    t = normalize_text(raw)
    c = _DISAMBIG_RE.sub("", t).strip()
    return c or t


def char_3grams(text: str) -> Set[str]:
    s = re.sub(r"\s+", "", normalize_text(text))
    if len(s) < 3:
        return {s} if s else set()
    return {s[i : i + 3] for i in range(len(s) - 2)}


def jaccard_3gram(a_grams: Set[str], b_grams: Set[str]) -> float:
    if not a_grams or not b_grams:
        return 0.0
    inter = len(a_grams & b_grams)
    if inter == 0:
        return 0.0
    return inter / float(len(a_grams) + len(b_grams) - inter)


def stable_qid(prefix: str, q: str, cids: Sequence[int]) -> str:
    h = hashlib.sha1(f"{q}|{'_'.join(map(str, sorted(cids)))}".encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{h}"


def is_decontextualized_question(question: str, title: str, chunk_text: str) -> bool:
    q = normalize_text(question)
    if len(q) < 8:
        return False
    if _PRONOUN_RE.search(q):
        return False
    if not _INTERROGATIVE_RE.search(q):
        return False
    ct = clean_title(title)
    if len(ct) >= 2 and ct in q:
        return True
    # Check if at least one distinctive 3+ char Kanji/Katakana/Latin span from the chunk appears in q
    ct_norm = normalize_text(chunk_text)
    for m in _ENTITY_SPAN_RE.finditer(q):
        sp = m.group(0).strip()
        if len(sp) >= 3 and sp in ct_norm and sp not in {"について", "における", "そのため", "ことである"}:
            return True
    return False


def download_if_needed(url: str, dest: str) -> str:
    if os.path.isfile(dest):
        return dest
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    urllib.request.urlretrieve(url, dest)
    return dest


def load_corpus_index(
    chunks_dir: str,
    target_titles: Optional[Set[str]] = None,
    lead_sample_cap: int = 40000,
    seed: int = 42,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[int, Dict[str, Any]], int]:
    """Stream chunks-*.jsonl once: store chunks matching target_titles (lazy 3-grams) + sampled lead chunks."""
    files = sorted(glob.glob(os.path.join(chunks_dir, "chunks-*.jsonl")))
    if not files:
        raise FileNotFoundError(f"No chunks-*.jsonl found under {chunks_dir}")
    by_title: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    lead_samples: List[Dict[str, Any]] = []
    rng = random.Random(seed)
    total_chunks = 0
    lead_seen = 0

    for fp in files:
        with open(fp, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                total_chunks += 1
                raw_t = obj.get("title") or ""
                title = normalize_text(raw_t)
                ct = clean_title(title)
                in_target = (target_titles is None) or (title in target_titles) or (ct in target_titles)
                is_lead = not obj.get("section_heading")

                need_lead = False
                replace_idx = -1
                if is_lead:
                    lead_seen += 1
                    if len(lead_samples) < lead_sample_cap:
                        need_lead = True
                    else:
                        j = rng.randrange(lead_seen)
                        if j < lead_sample_cap:
                            need_lead = True
                            replace_idx = j

                if not in_target and not need_lead:
                    continue

                cid = int(obj["chunk_id"])
                text = normalize_text(obj.get("text") or "")
                rec = {
                    "chunk_id": cid,
                    "title": title,
                    "clean_title": ct,
                    "section_heading": obj.get("section_heading"),
                    "text": text,
                    "grams3": None,
                }
                if in_target:
                    if title:
                        by_title[title].append(rec)
                    if ct and ct != title:
                        by_title[ct].append(rec)
                if need_lead:
                    if replace_idx < 0:
                        lead_samples.append(rec)
                    else:
                        lead_samples[replace_idx] = rec

    lead_by_cid = {int(rec["chunk_id"]): rec for rec in lead_samples}
    return by_title, lead_by_cid, total_chunks


def load_jsquad_rows(split: str, splits_dir: str, cache_dir: str) -> List[Dict[str, Any]]:
    # Prefer existing filtered files from Phase 1a if present for train, otherwise load JGLUE json directly
    if split == "train":
        local_p = os.path.join(splits_dir, "pool_jsquad_filtered.jsonl") if splits_dir else ""
        if local_p and os.path.isfile(local_p):
            with open(local_p, encoding="utf-8") as f:
                return [json.loads(ln) for ln in f if ln.strip()]
        url, fn = JSQUAD_TRAIN_URL, "jsquad_train-v1.3.json"
    else:
        url, fn = JSQUAD_VALID_URL, "jsquad_valid-v1.3.json"

    fp = download_if_needed(url, os.path.join(cache_dir, fn))
    with open(fp, encoding="utf-8") as f:
        raw = json.load(f)
    out: List[Dict[str, Any]] = []
    for art in raw.get("data", []):
        title = normalize_text(art.get("title") or "")
        for para in art.get("paragraphs", []):
            ctx = normalize_text(para.get("context") or "")
            if " [SEP] " in ctx:
                ctx = ctx.split(" [SEP] ", 1)[1].strip()
            for qa in para.get("qas", []):
                if qa.get("is_impossible"):
                    continue
                answers = qa.get("answers") or []
                if not answers:
                    continue
                ans = normalize_text(answers[0].get("text") or "")
                q = normalize_text(qa.get("question") or "")
                if title and ctx and q and ans:
                    out.append({
                        "article_title": title,
                        "context": ctx,
                        "evidence": ctx,
                        "question": q,
                        "answer": ans,
                    })
    return out


def load_jaquad_rows(split: str, splits_dir: str, cache_dir: str) -> List[Dict[str, Any]]:
    if split == "train" and splits_dir:
        local_p = os.path.join(splits_dir, "pool_jaquad_filtered.jsonl")
        if os.path.isfile(local_p):
            with open(local_p, encoding="utf-8") as f:
                return [json.loads(ln) for ln in f if ln.strip()]
    if split != "train" and splits_dir:
        combined = []
        for fn in ("val_jaquad.jsonl", "test_jaquad.jsonl"):
            p = os.path.join(splits_dir, fn)
            if os.path.isfile(p):
                with open(p, encoding="utf-8") as f:
                    combined.extend(json.loads(ln) for ln in f if ln.strip())
        if combined:
            return combined

    zpath = download_if_needed(JAQUAD_ZIP_URL, os.path.join(cache_dir, "jaquad_main.zip"))
    out: List[Dict[str, Any]] = []
    target_prefix = "train/" if split == "train" else "dev/"
    with zipfile.ZipFile(zpath) as zf:
        for name in zf.namelist():
            if target_prefix in name and name.endswith(".json"):
                raw = json.loads(zf.read(name).decode("utf-8"))
                for art in raw.get("data", []):
                    title = normalize_text(art.get("title") or "")
                    for para in art.get("paragraphs", []):
                        ctx = normalize_text(para.get("context") or "")
                        for qa in para.get("qas", []):
                            answers = qa.get("answers") or []
                            if not answers:
                                continue
                            ans = normalize_text(answers[0].get("text") or "")
                            q = normalize_text(qa.get("question") or "")
                            if title and ctx and q and ans:
                                out.append({
                                    "article_title": title,
                                    "context": ctx,
                                    "evidence": ctx,
                                    "question": q,
                                    "answer": ans,
                                })
    return out


def match_single_hop_against_corpus(
    rows: Sequence[Dict[str, Any]],
    source_name: str,
    corpus_by_title: Dict[str, List[Dict[str, Any]]],
    min_jaccard: float = 0.50,
    min_ans_len: int = 2,
) -> Tuple[List[Dict[str, Any]], Counter]:
    matched: List[Dict[str, Any]] = []
    stats = Counter()
    seen_cq: Set[Tuple[int, str]] = set()

    for r in rows:
        stats["total_in"] += 1
        title = normalize_text(r.get("article_title") or r.get("title") or "")
        ct = clean_title(title)
        cands = corpus_by_title.get(title) or corpus_by_title.get(ct)
        if not cands:
            stats["drop_no_title"] += 1
            continue

        ans = normalize_text(r.get("answer") or "")
        q = normalize_text(r.get("question") or "")
        if len(ans) < min_ans_len or ans in q:
            stats["drop_ans_invalid"] += 1
            continue

        ev_cache = None

        src_grams = None
        best_chunk = None
        best_sim = -1.0
        for ch in cands:
            if ans not in ch["text"]:
                continue
            if src_grams is None:
                src_grams = char_3grams(normalize_text(r.get("context") or ""))
            ev = normalize_text(r.get("evidence") or "") if ev_cache is None else ev_cache
            ev_cache = ev
            g3 = ch.get("grams3")
            if g3 is None:
                g3 = char_3grams(ch["text"])
                ch["grams3"] = g3
            sim = jaccard_3gram(src_grams, g3)
            if ev and len(ev) >= 12 and ev in ch["text"]:
                sim = max(sim, 0.85)
            if sim > best_sim:
                best_sim = sim
                best_chunk = ch

        if best_chunk is None or best_sim < min_jaccard:
            stats["drop_chunk_mismatch"] += 1
            continue

        if not is_decontextualized_question(q, best_chunk["title"], best_chunk["text"]):
            stats["drop_context_dependent"] += 1
            continue

        cid = int(best_chunk["chunk_id"])
        key = (cid, q)
        if key in seen_cq:
            stats["drop_dup"] += 1
            continue
        seen_cq.add(key)

        matched.append({
            "q_id": stable_qid(source_name, q, [cid]),
            "question": q,
            "answer": ans,
            "q_type": "single_hop",
            "synthesis_source": f"natural_{source_name}",
            "supporting_chunk_ids": [cid],
            "primary_chunk_id": cid,
            "supporting_titles": [best_chunk["title"]],
            "hop1_question": q,
            "hop2_question": None,
            "bridge_entity": None,
            "_sim": round(best_sim, 4),
        })
        stats["kept"] += 1
    return matched, stats


def load_jemhopqa_rows(split: str, cache_dir: str, local_path: str = "") -> List[Dict[str, Any]]:
    candidates = [local_path] if local_path else []
    candidates.extend([
        os.path.join(cache_dir, f"jemhopqa_{split}.json"),
        f"/content/drive/MyDrive/llm2026-final/Productions20261118/Phase1_Data_Synthesis/Phase1h_synthesize_data/jemhopqa_{split}.json",
        f"/content/drive/MyDrive/llm2026-final/Productions20261118/Phase1_Data_Synthesis/Phase1h_synthesize_data/JEMHopQA/corpus/{split}.json",
    ])
    fp = ""
    for c in candidates:
        if c and os.path.isfile(c):
            fp = c
            break
    if not fp:
        urls = JEMHOPQA_TRAIN_URLS if split == "train" else JEMHOPQA_DEV_URLS
        dest = os.path.join(cache_dir, f"jemhopqa_{split}.json")
        last_err: Optional[Exception] = None
        for u in urls:
            try:
                fp = download_if_needed(u, dest)
                break
            except Exception as exc:
                last_err = exc
        if not fp:
            raise RuntimeError(f"Failed to download JEMHopQA {split} from {urls}: {last_err}")
    with open(fp, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = list(data.values())
    return data


def _extract_jemhop_titles_and_terms(row: Dict[str, Any]) -> Tuple[List[str], List[List[str]]]:
    derivs = row.get("derivations") or []
    titles: List[str] = []
    terms_per_hop: List[List[str]] = []
    for d in derivs:
        if isinstance(d, (list, tuple)) and len(d) >= 3:
            subj, rel, obj = normalize_text(d[0]), normalize_text(d[1]), normalize_text(d[2])
            if subj:
                titles.append(subj)
                terms = [x for x in (obj, rel, subj) if x and len(x) >= 2]
                terms_per_hop.append(terms)
    return titles, terms_per_hop


def match_jemhopqa_against_corpus(
    rows: Sequence[Dict[str, Any]],
    split_tag: str,
    corpus_by_title: Dict[str, List[Dict[str, Any]]],
    map_yesno_ja: bool = True,
) -> Tuple[List[Dict[str, Any]], Counter]:
    matched: List[Dict[str, Any]] = []
    stats = Counter()

    for r in rows:
        stats["total_in"] += 1
        if r.get("time_dependent") is True:
            stats["drop_time_dependent"] += 1
            continue

        q = normalize_text(r.get("question") or "")
        raw_ans = normalize_text(r.get("answer") or "")
        if not q or not raw_ans:
            stats["drop_empty"] += 1
            continue

        titles, terms_per_hop = _extract_jemhop_titles_and_terms(r)
        uniq_titles = list(dict.fromkeys(titles))
        if len(uniq_titles) < 2:
            stats["drop_lt2_titles"] += 1
            continue

        # Require ALL derivation titles to exist in the distributed corpus
        cands_per_title: List[List[Dict[str, Any]]] = []
        missing_any = False
        for t in uniq_titles[:2]:
            cands = corpus_by_title.get(t) or corpus_by_title.get(clean_title(t))
            if not cands:
                missing_any = True
                break
            cands_per_title.append(cands)
        if missing_any:
            stats["drop_title_missing_in_corpus"] += 1
            continue

        ans_out = raw_ans
        if map_yesno_ja and raw_ans.upper() in ("YES", "NO"):
            ans_out = "はい" if raw_ans.upper() == "YES" else "いいえ"

        # Locate best matching chunk within each article via derivation value overlap
        chosen_chunks: List[Dict[str, Any]] = []
        ok_match = True
        for h_idx, cands in enumerate(cands_per_title):
            terms = terms_per_hop[h_idx] if h_idx < len(terms_per_hop) else []
            val_term = terms[0] if terms else ""
            # Also check raw_ans on final hop when not YES/NO
            best_c = None
            best_sc = -1
            for ch in cands:
                sc = 0
                if val_term and val_term in ch["text"]:
                    sc += 10
                if h_idx == 1 and raw_ans.upper() not in ("YES", "NO") and raw_ans in ch["text"]:
                    sc += 8
                for tm in terms[1:]:
                    if tm in ch["text"]:
                        sc += 2
                # Prefer lead chunk slightly on ties
                if not ch.get("section_heading"):
                    sc += 1
                if sc > best_sc:
                    best_sc = sc
                    best_c = ch
            # Require derivation object value (or final answer for non-YES/NO hop2) to appear in text
            has_fact = (
                best_c is not None
                and (
                    (val_term and val_term in best_c["text"])
                    or (h_idx == 1 and raw_ans.upper() not in ("YES", "NO") and raw_ans in best_c["text"])
                )
            )
            if not has_fact:
                ok_match = False
                break
            chosen_chunks.append(best_c)

        if not ok_match or len(chosen_chunks) < 2:
            stats["drop_fact_missing_in_text"] += 1
            continue

        cids = [int(c["chunk_id"]) for c in chosen_chunks]
        jtype = (r.get("type") or "").lower()
        q_type = "comparison_yesno" if raw_ans.upper() in ("YES", "NO") else (
            "comparison_same_pred" if "comp" in jtype else "bridge_normal"
        )
        matched.append({
            "q_id": stable_qid(f"jemhop_{split_tag}", q, cids),
            "question": q,
            "answer": ans_out,
            "q_type": q_type,
            "synthesis_source": f"natural_jemhopqa_{split_tag}",
            "supporting_chunk_ids": cids,
            "primary_chunk_id": cids[-1],
            "supporting_titles": [c["title"] for c in chosen_chunks],
            "hop1_question": q,
            "hop2_question": None,
            "bridge_entity": terms_per_hop[0][0] if terms_per_hop and terms_per_hop[0] else None,
        })
        stats["kept"] += 1

    return matched, stats


# Deterministic rule-linked non-date & YES/NO comparison templates (Q&A #57 compliant)
_NUMERIC_PATTERNS: List[Tuple[str, str, str, re.Pattern]] = [
    ("elevation_m", "標高が高い", "メートル", re.compile(r"標高[はが約]?\s*(\d{3,4}(?:\.\d+)?)\s*(?:m|メートル)")),
    ("area_km2", "面積が大きい", "平方キロメートル", re.compile(r"(?:総面積|面積)[はが約]?\s*(\d+(?:\.\d+)?)\s*(?:km²|km2|平方キロメートル)")),
    ("length_km", "全長が長い", "キロメートル", re.compile(r"(?:全長|総延長|長さ)[はが約]?\s*(\d+(?:\.\d+)?)\s*(?:km|キロメートル)")),
    ("episodes", "話数が多い", "話", re.compile(r"全\s*(\d{2,4})\s*話")),
    ("height_cm", "身長が高い", "cm", re.compile(r"身長[はが]?\s*(\d{3}(?:\.\d+)?)\s*(?:cm|センチ)")),
]

_CAT_PATTERNS: List[Tuple[str, str, re.Pattern]] = [
    ("prefecture", "所在地（都道府県）", re.compile(r"(北海道|青森県|岩手県|宮城県|秋田県|山形県|福島県|茨城県|栃木県|群馬県|埼玉県|千葉県|東京都|神奈川県|新潟県|富山県|石川県|福井県|山梨県|長野県|岐阜県|静岡県|愛知県|三重県|滋賀県|京都府|大阪府|兵庫県|奈良県|和歌山県|鳥取県|島根県|岡山県|広島県|山口県|徳島県|香川県|愛媛県|高知県|福岡県|佐賀県|長崎県|熊本県|大分県|宮崎県|鹿児島県|沖縄県)")),
]


def build_rule_linked_comparisons(
    corpus_by_cid: Dict[int, Dict[str, Any]],
    forbidden_titles: Set[str],
    num_items: int = 2500,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Counter]:
    """Build non-date numeric & YES/NO comparison items from corpus chunks via deterministic regex rules."""
    rng = random.Random(seed)
    num_buckets: Dict[str, List[Tuple[int, str, float]]] = defaultdict(list)
    cat_buckets: Dict[str, List[Tuple[int, str, str]]] = defaultdict(list)
    seen_title_per_pred: Set[Tuple[str, str]] = set()

    # Sample safely across lead chunks only (section_heading is None) to avoid partial context ambiguity
    cids = sorted(corpus_by_cid.keys())
    for cid in cids:
        ch = corpus_by_cid[cid]
        if ch.get("section_heading"):
            continue
        t = ch["title"]
        ct = ch["clean_title"]
        if t in forbidden_titles or ct in forbidden_titles or len(ct) < 2:
            continue
        txt = ch["text"]
        if ct not in txt[:120]:
            continue

        for pred_name, _, _, pat in _NUMERIC_PATTERNS:
            if (pred_name, ct) in seen_title_per_pred:
                continue
            m = pat.search(txt)
            if m:
                try:
                    val = float(m.group(1))
                    if val > 0:
                        num_buckets[pred_name].append((cid, ct, val))
                        seen_title_per_pred.add((pred_name, ct))
                except ValueError:
                    pass

        for pred_name, _, pat in _CAT_PATTERNS:
            if (pred_name, ct) in seen_title_per_pred:
                continue
            matches = pat.findall(txt[:250])
            if len(set(matches)) == 1:
                cat_buckets[pred_name].append((cid, ct, matches[0]))
                seen_title_per_pred.add((pred_name, ct))

    out: List[Dict[str, Any]] = []
    stats = Counter()
    target_num = int(num_items * 0.5)
    target_yn = num_items - target_num

    # 1. Numeric comparative QA ("Which has higher/larger X, A or B?")
    pred_map = {p[0]: p[1] for p in _NUMERIC_PATTERNS}
    all_num_cands: List[Tuple[str, Tuple[int, str, float], Tuple[int, str, float]]] = []
    for pred_name, items in num_buckets.items():
        if len(items) < 2:
            continue
        shuffled = list(items)
        rng.shuffle(shuffled)
        for i in range(0, len(shuffled) - 1, 2):
            a, b = shuffled[i], shuffled[i + 1]
            if a[1] != b[1] and abs(a[2] - b[2]) > 1e-6:
                all_num_cands.append((pred_name, a, b))
    rng.shuffle(all_num_cands)

    for pred_name, a, b in all_num_cands[:target_num]:
        desc = pred_map[pred_name]
        winner = a if a[2] > b[2] else b
        q = f"{a[1]}と{b[1]}では、{desc}のはどちらですか？"
        cids_pair = [a[0], b[0]]
        out.append({
            "q_id": stable_qid("rule_num", q, cids_pair),
            "question": q,
            "answer": winner[1],
            "q_type": "comparison_same_pred",
            "synthesis_source": "rule_linked_numeric",
            "supporting_chunk_ids": cids_pair,
            "primary_chunk_id": winner[0],
            "supporting_titles": [corpus_by_cid[c]["title"] for c in cids_pair],
            "hop1_question": q,
            "hop2_question": None,
            "bridge_entity": None,
        })
        stats["rule_numeric"] += 1

    # 2. YES/NO agreement QA ("Are A and B located in the same prefecture?")
    by_val: Dict[str, List[Tuple[int, str, str]]] = defaultdict(list)
    flat_cat: List[Tuple[int, str, str]] = []
    for items in cat_buckets.values():
        for it in items:
            by_val[it[2]].append(it)
            flat_cat.append(it)

    yn_pairs: List[Tuple[Tuple[int, str, str], Tuple[int, str, str], str]] = []
    vals_nonempty = [v for v, lst in by_val.items() if len(lst) >= 2]
    if vals_nonempty and len(flat_cat) >= 2:
        for _ in range(target_yn):
            if rng.random() < 0.5:
                v = rng.choice(vals_nonempty)
                a, b = rng.sample(by_val[v], 2)
                ans = "はい"
            else:
                a = rng.choice(flat_cat)
                b = rng.choice(flat_cat)
                tries = 0
                while b[2] == a[2] and tries < 10:
                    b = rng.choice(flat_cat)
                    tries += 1
                if b[2] == a[2]:
                    continue
                ans = "いいえ"
            if a[1] != b[1]:
                yn_pairs.append((a, b, ans))

    for a, b, ans in yn_pairs[:target_yn]:
        q = f"{a[1]}と{b[1]}の所在地（都道府県）は同じですか？"
        cids_pair = [a[0], b[0]]
        out.append({
            "q_id": stable_qid("rule_yn", q, cids_pair),
            "question": q,
            "answer": ans,
            "q_type": "comparison_yesno",
            "synthesis_source": "rule_linked_yesno",
            "supporting_chunk_ids": cids_pair,
            "primary_chunk_id": cids_pair[0],
            "supporting_titles": [corpus_by_cid[c]["title"] for c in cids_pair],
            "hop1_question": q,
            "hop2_question": None,
            "bridge_entity": None,
        })
        stats[f"rule_yesno_{'yes' if ans == 'はい' else 'no'}"] += 1

    return out, stats


def run_self_test() -> None:
    corpus_by_title = {
        "テスト記事A": [{"chunk_id": 10, "title": "テスト記事A", "clean_title": "テスト記事A", "section_heading": None, "text": "テスト記事Aは東京都にあり、標高1500mの観光名所です。", "grams3": char_3grams("テスト記事Aは東京都にあり、標高1500mの観光名所です。")}],
        "テスト記事B": [{"chunk_id": 20, "title": "テスト記事B", "clean_title": "テスト記事B", "section_heading": None, "text": "テスト記事Bも東京都にあり、標高2100mの山として知られます。", "grams3": char_3grams("テスト記事Bも東京都にあり、標高2100mの山として知られます。")}],
    }
    corpus_by_cid = {10: corpus_by_title["テスト記事A"][0], 20: corpus_by_title["テスト記事B"][0]}

    # Context-dependent pronoun question must be dropped; self-contained must survive
    s_rows = [
        {"article_title": "テスト記事A", "context": "テスト記事Aは東京都にあり、標高1500mの観光名所です。", "question": "テスト記事Aの標高はいくつですか？", "answer": "1500m"},
        {"article_title": "テスト記事A", "context": "テスト記事Aは東京都にあり、標高1500mの観光名所です。", "question": "この記事の標高はいくつですか？", "answer": "1500m"},
    ]
    m, st = match_single_hop_against_corpus(s_rows, "jsquad", corpus_by_title, min_jaccard=0.4)
    assert len(m) == 1 and st["drop_context_dependent"] == 1

    # JEMHopQA matching
    j_rows = [
        {"question": "テスト記事Aがある都市に同じく存在するのはテスト記事Bですか？", "answer": "YES", "time_dependent": False, "type": "comparison",
         "derivations": [["テスト記事A", "所在地", "東京都"], ["テスト記事B", "所在地", "東京都"]]},
        {"question": "現在はどこにありますか？", "answer": "東京都", "time_dependent": True,
         "derivations": [["テスト記事A", "所在地", "東京都"], ["テスト記事B", "所在地", "東京都"]]},
    ]
    jm, jst = match_jemhopqa_against_corpus(j_rows, "dev", corpus_by_title)
    assert len(jm) == 1 and jm[0]["answer"] == "はい" and jst["drop_time_dependent"] == 1

    # Rule-linked comparisons
    rc, r_st = build_rule_linked_comparisons(corpus_by_cid, forbidden_titles=set(), num_items=10, seed=42)
    assert len(rc) >= 1 and r_st["rule_numeric"] >= 1
    print("PREPARE_NATURAL_QA_CORPUS_MATCH_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 0 & Step 6: Strict Corpus-Matched Human Natural QA Builder")
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument("--qag_splits_dir", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase1_Data_Synthesis/Phase1a_prepare_qag/qag_v2_splits")
    parser.add_argument("--rag_eval_1200", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/rag_eval_1200.jsonl")
    parser.add_argument("--out_dir", default="natural_qa_matched_v1")
    parser.add_argument("--eval_jsquad_cap", type=int, default=300)
    parser.add_argument("--eval_jaquad_cap", type=int, default=150)
    parser.add_argument("--num_rule_comparisons", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    t0 = time.time()
    rng = random.Random(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    cache_dir = os.path.join(args.out_dir, "_download_cache")

    chunks_dir = os.path.join(args.local_data, "data", "chunks")

    # 1. Load human-authored datasets first to collect target article titles
    t_step = time.time()
    js_val_raw = load_jsquad_rows("valid", args.qag_splits_dir, cache_dir)
    js_tr_raw = load_jsquad_rows("train", args.qag_splits_dir, cache_dir)
    jq_val_raw = load_jaquad_rows("dev", args.qag_splits_dir, cache_dir)
    jq_tr_raw = load_jaquad_rows("train", args.qag_splits_dir, cache_dir)
    jem_dev_raw = load_jemhopqa_rows("dev", cache_dir)
    jem_tr_raw = load_jemhopqa_rows("train", cache_dir)

    target_titles: Set[str] = set()
    for pool in (js_val_raw, js_tr_raw, jq_val_raw, jq_tr_raw):
        for r in pool:
            t = normalize_text(r.get("article_title") or r.get("title") or "")
            if t:
                target_titles.add(t)
                target_titles.add(clean_title(t))
    for pool in (jem_dev_raw, jem_tr_raw):
        for r in pool:
            ts, _ = _extract_jemhop_titles_and_terms(r)
            for t in ts:
                target_titles.add(t)
                target_titles.add(clean_title(t))
    print(f"[NatQA] Loaded source QAs ({len(target_titles):,} unique target title keys) in {time.time() - t_step:.1f}s.", flush=True)

    t_step = time.time()
    corpus_by_title, lead_by_cid, total_chunks = load_corpus_index(
        chunks_dir, target_titles=target_titles, lead_sample_cap=40000, seed=args.seed
    )
    matched_chunks_kept = sum(len(v) for v in corpus_by_title.values())
    print(
        f"[NatQA] Streamed {total_chunks:,} chunks in {time.time() - t_step:.1f}s "
        f"(kept {matched_chunks_kept:,} candidate chunks across {len(corpus_by_title):,} title keys, "
        f"{len(lead_by_cid):,} lead samples).",
        flush=True,
    )

    # 2. Load rag_eval_1200 titles to guarantee zero leakage with existing synthetic eval set
    rag_eval_titles: Set[str] = set()
    if args.rag_eval_1200 and os.path.isfile(args.rag_eval_1200):
        with open(args.rag_eval_1200, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    o = json.loads(line)
                    for t in o.get("supporting_titles") or []:
                        nt = normalize_text(t)
                        if nt:
                            rag_eval_titles.add(nt)
                            rag_eval_titles.add(clean_title(nt))

    # 3. Match strictly against filtered corpus chunks (lazy 3-grams only on answer hits)
    t_step = time.time()
    js_val_m, js_val_st = match_single_hop_against_corpus(js_val_raw, "jsquad_val", corpus_by_title, min_jaccard=0.50)
    js_tr_m, js_tr_st = match_single_hop_against_corpus(js_tr_raw, "jsquad_tr", corpus_by_title, min_jaccard=0.50)
    jq_val_m, jq_val_st = match_single_hop_against_corpus(jq_val_raw, "jaquad_val", corpus_by_title, min_jaccard=0.50)
    jq_tr_m, jq_tr_st = match_single_hop_against_corpus(jq_tr_raw, "jaquad_tr", corpus_by_title, min_jaccard=0.50)
    jem_dev_m, jem_dev_st = match_jemhopqa_against_corpus(jem_dev_raw, "dev", corpus_by_title)
    jem_tr_m, jem_tr_st = match_jemhopqa_against_corpus(jem_tr_raw, "tr", corpus_by_title)
    print(f"[NatQA] Matched all datasets in {time.time() - t_step:.1f}s.", flush=True)

    # 3. Partition strictly article-disjoint Eval-Natural-Core vs Training Extra
    eval_items: List[Dict[str, Any]] = []
    eval_titles: Set[str] = set(rag_eval_titles)

    def _add_to_eval(cands: List[Dict[str, Any]], cap: int) -> None:
        shuffled = list(cands)
        rng.shuffle(shuffled)
        added = 0
        for it in shuffled:
            if added >= cap:
                break
            ts = {clean_title(t) for t in it["supporting_titles"]} | set(it["supporting_titles"])
            if ts & rag_eval_titles:
                continue
            eval_items.append({k: v for k, v in it.items() if not k.startswith("_")})
            eval_titles.update(ts)
            added += 1

    # Add all non-overlapping JEMHopQA dev + half of JEMHopQA train if dev yield is small
    _add_to_eval(jem_dev_m, cap=len(jem_dev_m))
    if len(eval_items) < 40 and jem_tr_m:
        jem_tr_disjoint = [
            it for it in jem_tr_m
            if not (({clean_title(t) for t in it["supporting_titles"]} | set(it["supporting_titles"])) & eval_titles)
        ]
        half = max(0, len(jem_tr_disjoint) // 2)
        _add_to_eval(jem_tr_disjoint, cap=half)

    _add_to_eval(js_val_m, cap=args.eval_jsquad_cap)
    _add_to_eval(jq_val_m, cap=args.eval_jaquad_cap)

    # 4. Build leak-free training pool from surviving human train items
    train_extra: List[Dict[str, Any]] = []
    for pool in (jem_tr_m, js_tr_m, jq_tr_m):
        for it in pool:
            ts = {clean_title(t) for t in it["supporting_titles"]} | set(it["supporting_titles"])
            if ts & eval_titles:
                continue
            train_extra.append({k: v for k, v in it.items() if not k.startswith("_")})

    # 5. Add rule-linked non-date numeric & YES/NO comparison items (excluding eval titles)
    rule_comps, rule_stats = build_rule_linked_comparisons(
        lead_by_cid, forbidden_titles=eval_titles, num_items=args.num_rule_comparisons, seed=args.seed
    )
    train_extra.extend(rule_comps)

    # Strict leak assertion
    train_titles = set()
    for it in train_extra:
        for t in it["supporting_titles"]:
            train_titles.add(t)
            train_titles.add(clean_title(t))
    overlap = train_titles & eval_titles
    assert not overlap, f"FATAL: Title overlap detected between train_extra and eval: {len(overlap)}"

    eval_path = os.path.join(args.out_dir, "eval_natural_core.jsonl")
    with open(eval_path, "w", encoding="utf-8") as f:
        for it in eval_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    train_path = os.path.join(args.out_dir, "train_natural_qa_extra.jsonl")
    with open(train_path, "w", encoding="utf-8") as f:
        for it in train_extra:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    summary = {
        "auto_wiki_qa_excluded": True,
        "eval_natural_core_count": len(eval_items),
        "eval_natural_by_source": dict(Counter(it["synthesis_source"] for it in eval_items)),
        "eval_natural_by_type": dict(Counter(it["q_type"] for it in eval_items)),
        "train_extra_count": len(train_extra),
        "train_extra_by_source": dict(Counter(it["synthesis_source"] for it in train_extra)),
        "train_extra_by_type": dict(Counter(it["q_type"] for it in train_extra)),
        "match_stats": {
            "jsquad_val": dict(js_val_st),
            "jsquad_tr": dict(js_tr_st),
            "jaquad_val": dict(jq_val_st),
            "jaquad_tr": dict(jq_tr_st),
            "jemhop_dev": dict(jem_dev_st),
            "jemhop_tr": dict(jem_tr_st),
            "rule_comparisons": dict(rule_stats),
        },
        "leak_check_overlap_titles": len(overlap),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(args.out_dir, "natural_qa_prep_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
