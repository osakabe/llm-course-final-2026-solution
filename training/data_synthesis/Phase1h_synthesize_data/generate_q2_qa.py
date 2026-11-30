"""
generate_q2_gold_qa.py
================================================================================
【Step 2: 指定語付きシングルホップ QA (Q2) 生成 ＆ 5段階品質フィルタリング】
  ・入力1: generate_single_hop_gold_qa.py で作成した Gold Q1 (single_hop_gold_qa.jsonl)
  ・入力2: Wikipedia 全チャンクコーパス (chunks_dir / chunks-*.jsonl)
  ・使用モデル: 学習済み Q2-qwen + QA Reader (+ オプション Ruri v3 Reranker)

【Q1 と同等の5段階品質フィルタリング】
  0. Pre-Filter (事前チャンク選別 ＆ 高速 Trie-Regex + Reservoir サンプリング):
     - Q1 の答え (A1＝指定語) を含む別記事チャンクをコーパス全体から偏りなく抽出
     - 境界チェック（「東京都」内の「京都」や中黒複合語を除外）＆ 括弧表記の自動解決
     - Q1 記事タイトルや Q1 固有エンティティが混入したチャンク2を事前除外
  1. Stage 1 / 第1層 (Python決定論的ガードレール & SudachiPy 境界検証):
     - validate_q2_generated_output による完全閉域検証 + 指定語の根拠文/質問文存在・
       質問内1回出現・助詞境界チェック
  2. Stage 1 併設 / 第2層 (Q2-qwen 生成対数尤度フィルタ):
     - q2_mean_logprob >= -0.25
  3. Stage 2 / 第3層 (QA Reader による Q2 単体読解往復一貫性検証):
     - generate_single_hop_gold_qa.run_stage2_reader_roundtrip を直接再利用
     - 文字 F1 >= 0.80 (または包含一致 & F1 >= 0.70) かつ reader_mean_logprob >= -0.40
  4. Stage 3 (オプション) / 第4層 (Ruri v3 Reranker 関連度検証):
     - --use_reranker 指定時、run_stage3_ruri_reranker を直接再利用 (score >= 0.85)
  5. 出力: q2_gold_qa.jsonl (次工程 synthesize_multihop_qa.py で Q1 と統合)
================================================================================
"""

import os
import sys
import re
import glob
import json
import time
import random
import argparse
from collections import Counter, defaultdict
from typing import List, Dict, Any, Optional, Tuple, Iterable, Set

for _cand_dir in [
    os.path.dirname(os.path.abspath(__file__)),
    "/content",
    "/content/drive/MyDrive/llm2026-final/20261117/1. Data Generation(Qwen-LoRA)",
    r"G:\マイドライブ\llm2026-final\20261117\1. Data Generation(Qwen-LoRA)",
    "/content/drive/MyDrive/5_大規模言語モデル2026/2",
    "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA",
    "/content/drive/MyDrive/generate_eval_data",
]:
    if os.path.isdir(_cand_dir) and _cand_dir not in sys.path:
        sys.path.append(_cand_dir)
if not any(os.path.exists(os.path.join(_d, "synthesize_multihop_qa.py")) for _d in sys.path if _d):
    for _hit in (
        glob.glob("/content/*/synthesize_multihop_qa.py")
        + glob.glob("/content/drive/MyDrive/*/synthesize_multihop_qa.py")
        + glob.glob("/content/drive/MyDrive/*/*/synthesize_multihop_qa.py")
    ):
        _hit_dir = os.path.dirname(_hit)
        if _hit_dir not in sys.path:
            sys.path.append(_hit_dir)

from generate_single_hop_gold_qa import (
    normalize_text,
    get_clean_title,
    evaluate_prefilter,
    run_stage2_reader_roundtrip,
    run_stage3_ruri_reranker,
    auto_find_chunks_source,
    auto_find_reader_model,
    get_vllm_runtime_config,
    create_vllm_engine,
    cleanup_vllm_memory,
    format_progress_eta,
    sync_outputs_to_drive,
)
from prepare_q2_jaquad_splits import Q2_SYSTEM_PROMPT
from train_final_full_q2_model import (
    build_q2_user_prompt,
    validate_q2_generated_output,
)
from synthesize_multihop_qa import (
    relativize_question,
    is_clean_relative_clause,
    is_valid_bridge_answer,
    extract_q1_key_entities,
    auto_find_single_hop_input,
    load_jsonl,
    _extract_qa_fields,
)

# Step 3 チャンク逆引き時の右境界（直後に助詞・句読点・閉じ括弧等が続くこと）
TARGET_RIGHT_BOUNDARY_RE = re.compile(
    r"^(?:は|が|を|に|で|と|へ|も|や|の|から|より|まで|って|では|には|とは|へは|"
    r"など|こそ|だけ|ばかり|すら|さえ|、|。|，|．|,|\.|\s|$|[）\)」』〉》】])"
)
KATAKANA_CHAR_RE = re.compile(r"[ァ-ヶー]")
KANJI_CHAR_RE = re.compile(r"[一-龠々]")
ASCII_ALNUM_RE = re.compile(r"[A-Za-z0-9]")


# ==============================================================================
# 高速 Trie-Regex 構築 & ストリーミング・チャンク逆引き検索
# ==============================================================================

def _build_trie_regex_pattern(words: List[str]) -> str:
    """文字列リストから接頭辞木 (Trie) 正規表現文字列を構築する。"""
    trie: Dict[str, Any] = {}
    for w in words:
        node = trie
        for ch in w:
            node = node.setdefault(ch, {})
        node[""] = None

    def _emit(node: Dict[str, Any]) -> str:
        has_end = "" in node
        children = [(k, v) for k, v in node.items() if k != ""]
        if not children:
            return ""
        children.sort(key=lambda kv: kv[0])
        parts: List[str] = []
        for ch, sub in children:
            sub_pat = _emit(sub)
            parts.append(re.escape(ch) + sub_pat)
        alt = parts[0] if len(parts) == 1 else "(?:" + "|".join(parts) + ")"
        if has_end:
            return f"(?:{alt})?" if len(parts) > 1 or len(alt) > 2 else f"{alt}?"
        return alt

    return _emit(trie)


def compile_chunked_trie_regexes(
    words: List[str],
    batch_size: int = 2000,
) -> List[re.Pattern]:
    """数万語のターゲット語群でも安定コンパイルできるよう batch_size 件ごとに Trie 正規表現を構築する。"""
    unique_sorted = sorted({w for w in words if w}, key=lambda x: (-len(x), x))
    patterns: List[re.Pattern] = []

    def _compile_slice(sub: List[str]) -> None:
        if not sub:
            return
        try:
            pat = _build_trie_regex_pattern(sub)
            patterns.append(re.compile(pat))
        except (re.error, RecursionError):
            if len(sub) == 1:
                patterns.append(re.compile(re.escape(sub[0])))
            else:
                mid = len(sub) // 2
                _compile_slice(sub[:mid])
                _compile_slice(sub[mid:])

    for i in range(0, len(unique_sorted), batch_size):
        _compile_slice(unique_sorted[i : i + batch_size])

    return patterns


def _resolve_clean_surface_in_text(
    text: str,
    start: int,
    end: int,
    raw_target: str,
    orig_target: str = "",
) -> Optional[str]:
    """
    テキスト中のマッチ位置 [start:end] が語の途中切り出し（「東京都」内の「京都」等）
    でないかを境界検査し、Q2-qwen へ渡すべき厳密な部分文字列 (surface) を返す。
    """
    left_ch = text[start - 1] if start > 0 else ""
    right_ch = text[end] if end < len(text) else ""

    if left_ch == "『" and right_ch == "』":
        if TARGET_RIGHT_BOUNDARY_RE.match(text[end + 1 :]):
            return f"『{raw_target}』"
        return None
    if left_ch == "「" and right_ch == "」":
        if TARGET_RIGHT_BOUNDARY_RE.match(text[end + 1 :]):
            return f"「{raw_target}」"
        return None

    if left_ch in ("・", "･") or right_ch in ("・", "･"):
        return None

    if left_ch:
        first_ch = raw_target[0]
        if ASCII_ALNUM_RE.match(first_ch) and ASCII_ALNUM_RE.match(left_ch):
            return None
        if KATAKANA_CHAR_RE.match(first_ch) and KATAKANA_CHAR_RE.match(left_ch):
            return None
        if len(raw_target) <= 3 and KANJI_CHAR_RE.match(first_ch) and KANJI_CHAR_RE.match(left_ch):
            return None

    if not TARGET_RIGHT_BOUNDARY_RE.match(text[end:]):
        return None

    if orig_target and orig_target == raw_target:
        return orig_target
    return raw_target


def iter_chunks_from_source(chunks_source: Any) -> Iterable[Dict[str, Any]]:
    """ディレクトリ (chunks-*.jsonl)、単一 .jsonl/.json ファイル、または list[dict] から遅延読み込みする。"""
    if isinstance(chunks_source, (list, tuple)):
        for item in chunks_source:
            if isinstance(item, dict):
                yield item
        return

    if not isinstance(chunks_source, str) or not os.path.exists(chunks_source):
        raise FileNotFoundError(f"チャンク入力が見つかりません: {chunks_source}")

    if os.path.isdir(chunks_source):
        files = sorted(glob.glob(os.path.join(chunks_source, "*.jsonl")))
        if not files:
            files = sorted(glob.glob(os.path.join(chunks_source, "**", "*.jsonl"), recursive=True))
        if not files:
            files = sorted(glob.glob(os.path.join(chunks_source, "*.json")))
        if not files:
            raise FileNotFoundError(f"ディレクトリ内に .jsonl/.json ファイルが見つかりません: {chunks_source}")
    else:
        files = [chunks_source]

    for fp in files:
        if fp.endswith(".json"):
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
            items = data if isinstance(data, list) else data.get("chunks", data.get("data", []))
            for item in items:
                if isinstance(item, dict):
                    yield item
        else:
            with open(fp, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict):
                        yield obj


def search_chunks_for_q1_answers(
    valid_q1_list: List[Dict[str, Any]],
    chunks_source: Any,
    chunks_per_q1: int = 10,
    max_q2_tasks: int = 60000,
    seed: int = 42,
    reservoir_body_cap: int = 80,
    reservoir_title_cap: int = 30,
    max_bridge_df_ratio: float = 0.01,
    min_chunks_for_df_filter: int = 1000,
    progress_every: int = 50000,
) -> Tuple[List[Dict[str, Any]], Counter]:
    """
    Q1 の答え（指定語 A1）ごとに別記事チャンクを高速 Bigram 索引 + Reservoir Sampling で抽出し、
    超高頻度ブリッジ語 (DF上位) を除外しつつ、重複推論を防ぐため (chunk_id2, target_word) 単位で一意化する。
    """
    rng = random.Random(seed)
    stats = Counter()

    raw_to_q1s: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    raw_to_orig_ans: Dict[str, str] = {}
    for q1 in valid_q1_list:
        orig_ans = normalize_text(q1["answer"])
        raw_t = orig_ans.strip("『』「」〈〉《》")
        if len(raw_t) < 2:
            continue
        raw_to_q1s[raw_t].append(q1)
        raw_to_orig_ans.setdefault(raw_t, orig_ans)

    unique_raw_targets = sorted(raw_to_q1s.keys())
    stats["unique_valid_q1_answers"] = len(unique_raw_targets)
    if not unique_raw_targets:
        return [], stats

    t0 = time.time()
    p2_to_words: Dict[str, List[str]] = defaultdict(list)
    for raw_t in unique_raw_targets:
        p2_to_words[raw_t[:2]].append(raw_t)
    p2_keys = set(p2_to_words.keys())
    print(
        f"[*] [Stage 0 検索] 高速 Bigram 索引を構築完了 "
        f"({len(unique_raw_targets):,} 語 / {len(p2_keys):,} キー, {time.time() - t0:.2f}s)",
        flush=True,
    )

    # (c_id, c_raw_title, c_title, c_text, surface, match_pos, pf_res)
    title_pools: Dict[str, List[Tuple[Any, str, str, str, str, int, Dict[str, Any]]]] = defaultdict(list)
    title_seen: Counter = Counter()
    body_pools: Dict[str, List[Tuple[Any, str, str, str, str, int, Dict[str, Any]]]] = defaultdict(list)
    body_seen: Counter = Counter()

    def _reservoir_push(
        pools: Dict[str, List[Any]],
        seen_cnt: Counter,
        cap: int,
        key: str,
        item: Any,
    ) -> None:
        seen_cnt[key] += 1
        cnt = seen_cnt[key]
        pool = pools[key]
        if len(pool) < cap:
            pool.append(item)
        else:
            j = rng.randrange(cnt)
            if j < cap:
                pool[j] = item

    t_scan0 = time.time()
    scanned = 0
    for raw_ch in iter_chunks_from_source(chunks_source):
        scanned += 1
        if progress_every > 0 and scanned % progress_every == 0:
            elapsed_s = max(time.time() - t_scan0, 1e-6)
            rate = scanned / elapsed_s
            print(
                f"  [Stage 0 走査] {scanned:,} チャンク完了 "
                f"({elapsed_s:.1f}s | {rate:,.0f}件/s) | ヒットチャンク: {stats['chunks_matched_any_target']:,}",
                flush=True,
            )

        c_raw_text = raw_ch.get("text") or raw_ch.get("context") or raw_ch.get("chunk_text") or ""
        if not c_raw_text or len(c_raw_text) < 50:
            continue
        c_text = normalize_text(c_raw_text)
        c_raw_title = raw_ch.get("clean_title") or raw_ch.get("title") or ""
        c_title = get_clean_title(c_raw_title) if c_raw_title else ""
        c_id = raw_ch.get("chunk_id", scanned)

        bgs = set(map("".join, zip(c_text, c_text[1:])))
        common = bgs & p2_keys
        if not common:
            continue

        matched_surfaces: Dict[str, Tuple[str, int]] = {}
        for bg in sorted(common):
            for raw_t in p2_to_words[bg]:
                pos = c_text.find(raw_t)
                while pos != -1:
                    existing = matched_surfaces.get(raw_t)
                    if existing and existing[0].startswith(("『", "「")):
                        break
                    surface = _resolve_clean_surface_in_text(
                        c_text, pos, pos + len(raw_t), raw_t, raw_to_orig_ans.get(raw_t, "")
                    )
                    if surface:
                        surface_pos = pos - 1 if surface.startswith(("『", "「")) and pos > 0 else pos
                        matched_surfaces[raw_t] = (surface, surface_pos)
                        if surface.startswith(("『", "「")):
                            break
                    pos = c_text.find(raw_t, pos + 1)

        if not matched_surfaces:
            continue

        pref_res = evaluate_prefilter({
            "chunk_id": c_id,
            "title": c_raw_title or c_title,
            "text": c_text,
        })
        if not pref_res.get("prefilter_ok", False):
            stats["chunk_skip_prefilter"] += 1
            continue

        stats["chunks_matched_any_target"] += 1
        for raw_t, (surface, match_pos) in matched_surfaces.items():
            entry = (c_id, c_raw_title or c_title, c_title, c_text, surface, match_pos, pref_res)
            if c_title == raw_t:
                _reservoir_push(title_pools, title_seen, reservoir_title_cap, raw_t, entry)
            else:
                _reservoir_push(body_pools, body_seen, reservoir_body_cap, raw_t, entry)

    stats["chunks_scanned"] = scanned
    print(
        f"[*] [Stage 0 検索] 全 {scanned:,} チャンク走査完了 ({time.time() - t_scan0:.1f}s) "
        f"| ヒットチャンク: {stats['chunks_matched_any_target']:,}",
        flush=True,
    )

    # Q1 ごとに別記事チャンクを均等サンプリングし、(c2_id, surface) 単位で一意化（ラウンドロビン配分）
    task_map: Dict[Tuple[Any, str], Dict[str, Any]] = {}
    q2_tasks: List[Dict[str, Any]] = []
    per_q1_sampled_lists: List[List[Any]] = []

    raw_target_keys = list(raw_to_q1s.keys())
    rng.shuffle(raw_target_keys)

    for raw_t in raw_target_keys:
        q1_group = list(raw_to_q1s[raw_t])
        t_pool = title_pools.get(raw_t, [])
        b_pool = body_pools.get(raw_t, [])
        if not t_pool and not b_pool:
            stats["q1_answer_no_matching_chunk"] += len(q1_group)
            continue

        total_hits = title_seen[raw_t] + body_seen[raw_t]
        if max_bridge_df_ratio > 0 and scanned >= min_chunks_for_df_filter:
            if (total_hits / scanned) >= max_bridge_df_ratio:
                stats["skip_high_df_generic_bridge"] += len(q1_group)
                continue

        rng.shuffle(q1_group)
        for q1 in q1_group:
            t1 = q1["title"]
            c1_id = q1["chunk_id"]
            q1_ents = extract_q1_key_entities(q1["question"], t1, raw_t)

            valid_t: List[Any] = []
            valid_b: List[Any] = []
            seen_c2_ids: Set[Any] = set()

            for src_pool, dst_pool in ((t_pool, valid_t), (b_pool, valid_b)):
                for entry in src_pool:
                    c2_id, _, c2_title, c2_text, _, _, _ = entry
                    if c2_id in seen_c2_ids:
                        continue
                    if c2_title == t1 or (c1_id is not None and c1_id == c2_id):
                        continue
                    if t1 and t1 in c2_text:
                        continue
                    if any(ent in c2_text for ent in q1_ents):
                        continue
                    seen_c2_ids.add(c2_id)
                    dst_pool.append(entry)

            if not valid_t and not valid_b:
                stats["q1_no_disjoint_chunk2"] += 1
                continue

            rng.shuffle(valid_t)
            rng.shuffle(valid_b)
            sampled = (valid_t + valid_b)[:chunks_per_q1]
            if sampled:
                per_q1_sampled_lists.append(sampled)

    for round_idx in range(max(chunks_per_q1, 0)):
        if len(q2_tasks) >= max_q2_tasks:
            break
        for sampled in per_q1_sampled_lists:
            if round_idx >= len(sampled):
                continue
            c2_id, c2_raw_title, c2_title, c2_text, surface, match_pos, pref_res = sampled[round_idx]
            key = (c2_id, surface)
            if key in task_map:
                task_map[key]["source_q1_count"] += 1
                continue
            if len(q2_tasks) >= max_q2_tasks:
                break
            task_obj = {
                "chunk_id": c2_id,
                "title": c2_raw_title,
                "clean_title": c2_title,
                "text": c2_text,
                "target_word": surface,
                "raw_target_word": surface.strip("『』「」〈〉《》"),
                "target_match_pos": match_pos,
                "source_q1_count": 1,
                "pf_title_ok": pref_res.get("pf_title_ok", True),
                "pf_section_ok": pref_res.get("pf_section_ok", True),
                "pf_length_ok": pref_res.get("pf_length_ok", True),
                "pf_sentence_count_ok": pref_res.get("pf_sentence_count_ok", True),
                "pf_has_entity_ok": pref_res.get("pf_has_entity_ok", True),
                "prefilter_ok": pref_res.get("prefilter_ok", True),
                "prefilter_failed_rules": pref_res.get("prefilter_failed_rules", []),
            }
            task_map[key] = task_obj
            q2_tasks.append(task_obj)
            stats["q2_tasks_created"] += 1

    return q2_tasks, stats


def extract_focused_q2_context(
    text: str,
    target_word: str,
    window_sentences: int = 1,
    max_chars: int = 420,
    match_pos: Optional[int] = None,
) -> str:
    """
    指定語 (target_word) を含む文とその前後ウィンドウ文を、元テキストから
    一字一句違わぬ連続部分文字列として切り出す（根拠文抽出精度の向上用）。
    """
    if not text or not target_word or len(text) <= max_chars:
        return text

    raw_t = target_word.strip("『』「」〈〉《》")
    if match_pos is not None and 0 <= match_pos < len(text):
        if not (text.startswith(target_word, match_pos) or (raw_t and text.startswith(raw_t, match_pos))):
            match_pos = None
    if match_pos is None or match_pos < 0 or match_pos >= len(text):
        match_pos = text.find(target_word)
        if match_pos < 0 and raw_t:
            match_pos = text.find(raw_t)
    if match_pos < 0:
        return text

    spans: List[Tuple[int, int]] = []
    start = 0
    n = len(text)
    for idx, ch in enumerate(text):
        if ch == "。":
            end = idx + 1
            if end > start:
                spans.append((start, end))
            start = end
    if start < n:
        spans.append((start, n))
    if not spans:
        return text

    hit_idx = 0
    for s_idx, (s_start, s_end) in enumerate(spans):
        if s_start <= match_pos < s_end:
            hit_idx = s_idx
            break

    lo = max(0, hit_idx - max(window_sentences, 0))
    hi = min(len(spans) - 1, hit_idx + max(window_sentences, 0))
    win_text = text[spans[lo][0] : spans[hi][1]].strip()
    if window_sentences == 0 and len(win_text) < 40:
        lo = max(0, hit_idx - 1)
        hi = min(len(spans) - 1, hit_idx + 1)
        win_text = text[spans[lo][0] : spans[hi][1]].strip()

    if len(win_text) > max_chars and window_sentences > 0:
        core = text[spans[hit_idx][0] : spans[hit_idx][1]].strip()
        if len(core) >= 40:
            return core

    return win_text if (target_word in win_text or target_word.strip("『』「」〈〉《》") in win_text) else text


# ==============================================================================
# Stage 1: Q2-qwen 生成 + 第1層 (validate_q2_generated_output) + 第2層 (Logprob)
# ==============================================================================

def _build_q2_stage1_prompt(
    tokenizer: Any,
    rec: Dict[str, Any],
    context_text: str,
    max_input_tokens: int,
) -> Optional[str]:
    user_msg = build_q2_user_prompt(rec["clean_title"], rec["target_word"], context_text)
    conv = [
        {"role": "system", "content": Q2_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    p_str = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    if len(tokenizer.encode(p_str, add_special_tokens=False)) > max_input_tokens:
        return None
    return p_str


def run_q2_stage1_generation(
    q2_tasks: List[Dict[str, Any]],
    q2_model_path: str,
    min_q2_logprob: float,
    runtime_cfg: Dict[str, Any],
    fast_funnel: bool = True,
    use_focused_context: bool = True,
    q2_retry_n: int = 4,
    q2_retry_temp: float = 0.7,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Counter]:
    from vllm import SamplingParams
    from transformers import AutoTokenizer
    try:
        from vllm.sampling_params import GuidedDecodingParams
    except ImportError:
        GuidedDecodingParams = None

    stats = Counter()
    if not q2_tasks:
        return [], [], stats

    max_model_len = max(int(runtime_cfg.get("max_model_len", 1536)), 1536)
    max_input_tokens = max_model_len - 300
    print(
        f"\n[Stage 1] Q2-qwen モデルをロード中: {q2_model_path} "
        f"(max_model_len={max_model_len}, focused_ctx={use_focused_context}, retry_n={q2_retry_n})"
    )
    tokenizer = AutoTokenizer.from_pretrained(q2_model_path, trust_remote_code=True)
    llm = create_vllm_engine(q2_model_path, runtime_cfg, max_model_len=max_model_len)

    json_regex = (
        r'\{\s*"根拠文"\s*:\s*"[^"\\\n\r\t]+"\s*,'
        r'\s*"質問"\s*:\s*"[^"\\\n\r\t]+"\s*,'
        r'\s*"答え"\s*:\s*"[^"\\\n\r\t]+"\s*\}'
    )
    guided_arg = GuidedDecodingParams(regex=json_regex) if GuidedDecodingParams is not None else {"regex": json_regex}

    def _make_sp(temp: float, n_out: int) -> SamplingParams:
        top_p = 0.95 if temp > 0 else 1.0
        try:
            return SamplingParams(
                temperature=temp,
                top_p=top_p,
                n=n_out,
                max_tokens=256,
                logprobs=1,
                guided_decoding=guided_arg,
            )
        except Exception:
            return SamplingParams(
                temperature=temp,
                top_p=top_p,
                n=n_out,
                max_tokens=256,
                logprobs=1,
            )

    sampling_greedy = _make_sp(0.0, 1)
    sampling_retry = _make_sp(q2_retry_temp, max(int(q2_retry_n), 1)) if q2_retry_n > 1 else None

    batch_size = runtime_cfg["batch_size"]
    all_records: List[Dict[str, Any]] = []
    retry_queue: List[Dict[str, Any]] = []
    t0 = time.time()

    # Pass 1: Greedy (temperature=0.0)
    for start in range(0, len(q2_tasks), batch_size):
        batch = q2_tasks[start : start + batch_size]
        safe_tasks: List[Dict[str, Any]] = []
        prompts: List[str] = []

        for task in batch:
            rec = dict(task)
            prompt_ctx = (
                extract_focused_q2_context(
                    rec["text"],
                    rec["target_word"],
                    window_sentences=1,
                    match_pos=rec.get("target_match_pos"),
                )
                if use_focused_context
                else rec["text"]
            )
            p_str = _build_q2_stage1_prompt(tokenizer, rec, prompt_ctx, max_input_tokens)
            if p_str is None and prompt_ctx != rec["text"]:
                p_str = _build_q2_stage1_prompt(tokenizer, rec, rec["text"], max_input_tokens)
            if p_str is None:
                stats["fail_q2_prompt_too_long"] += 1
                rec["layer1_ok"] = False
                rec["layer1_failed_rules"] = ["Q2_PROMPT_TOO_LONG"]
                rec["layer2_ok"] = False
                rec["l3_roundtrip_f1_ok"] = False
                rec["l3_reader_logprob_ok"] = False
                rec["layer3_ok"] = False
                rec["q2_retry_recovered"] = False
                all_records.append(rec)
                continue
            safe_tasks.append(rec)
            prompts.append(p_str)

        outputs = llm.generate(prompts, sampling_greedy, use_tqdm=False) if prompts else []

        for rec, out in zip(safe_tasks, outputs):
            cand = out.outputs[0]
            gen_text = cand.text.strip()
            mean_logp = (
                cand.cumulative_logprob / max(len(cand.token_ids), 1)
                if cand.cumulative_logprob is not None
                else -999.0
            )
            l1_res, parsed = validate_q2_generated_output(
                rec["clean_title"], rec["target_word"], rec["text"], gen_text
            )
            l1_ok = bool(l1_res.get("layer1_ok"))
            l1_reason = l1_res.get("layer1_reason", "UNKNOWN")
            l2_ok = bool(mean_logp >= min_q2_logprob)

            rec["evidence"] = parsed["根拠文"] if parsed else ""
            rec["question"] = parsed["質問"] if parsed else ""
            rec["answer"] = parsed["答え"] if parsed else ""
            rec["raw_answer"] = rec["answer"]
            rec["q2_mean_logprob"] = round(float(mean_logp), 4)
            rec["layer1_ok"] = l1_ok
            rec["layer1_failed_rules"] = [] if l1_ok else [l1_reason]
            rec["layer2_ok"] = l2_ok
            rec["q2_retry_recovered"] = False

            if not (l1_ok and l2_ok) and sampling_retry is not None:
                retry_queue.append(rec)
            all_records.append(rec)

        done = min(start + batch_size, len(q2_tasks))
        eta_str = format_progress_eta(done, len(q2_tasks), time.time() - t0)
        p1_ok = sum(1 for r in all_records if r.get("layer1_ok") and r.get("layer2_ok"))
        print(
            f"  [Stage 1 Pass1] {done:,}/{len(q2_tasks):,} 件 ({eta_str}) "
            f"| L1+L2合格: {p1_ok:,} | リトライ待ち: {len(retry_queue):,}",
            flush=True,
        )

    # Pass 2: 不合格タスクのみ temperature > 0, n=q2_retry_n で多様サンプリング救済
    if retry_queue and sampling_retry is not None:
        retry_batch = max(batch_size // max(int(q2_retry_n), 1), 32)
        t_r0 = time.time()
        print(f"  [Stage 1 Pass2] 不合格 {len(retry_queue):,} 件に対し n={q2_retry_n} リトライ生成を実行中...", flush=True)
        for start in range(0, len(retry_queue), retry_batch):
            batch = retry_queue[start : start + retry_batch]
            safe_recs: List[Dict[str, Any]] = []
            prompts: List[str] = []
            for rec in batch:
                first_reason = (rec.get("layer1_failed_rules") or [""])[0]
                if use_focused_context:
                    win_s = 0 if first_reason == "TARGET_WORD_NOT_IN_EVIDENCE" else 1
                    ctx_r = extract_focused_q2_context(
                        rec["text"],
                        rec["target_word"],
                        window_sentences=win_s,
                        match_pos=rec.get("target_match_pos"),
                    )
                else:
                    ctx_r = rec["text"]
                p_str = _build_q2_stage1_prompt(tokenizer, rec, ctx_r, max_input_tokens)
                if p_str is not None:
                    safe_recs.append(rec)
                    prompts.append(p_str)

            outputs = llm.generate(prompts, sampling_retry, use_tqdm=False) if prompts else []
            for rec, out in zip(safe_recs, outputs):
                best_pass: Optional[Tuple[float, Dict[str, str], str]] = None
                for cand in out.outputs:
                    gen_text = cand.text.strip()
                    mean_logp = (
                        cand.cumulative_logprob / max(len(cand.token_ids), 1)
                        if cand.cumulative_logprob is not None
                        else -999.0
                    )
                    l1_res, parsed = validate_q2_generated_output(
                        rec["clean_title"], rec["target_word"], rec["text"], gen_text
                    )
                    if bool(l1_res.get("layer1_ok")) and bool(mean_logp >= min_q2_logprob) and parsed is not None:
                        if best_pass is None or mean_logp > best_pass[0]:
                            best_pass = (mean_logp, parsed, "OK")
                if best_pass is not None:
                    best_lp, best_parsed, _ = best_pass
                    rec["evidence"] = best_parsed["根拠文"]
                    rec["question"] = best_parsed["質問"]
                    rec["answer"] = best_parsed["答え"]
                    rec["raw_answer"] = best_parsed["答え"]
                    rec["q2_mean_logprob"] = round(float(best_lp), 4)
                    rec["layer1_ok"] = True
                    rec["layer1_failed_rules"] = []
                    rec["layer2_ok"] = True
                    rec["q2_retry_recovered"] = True
                    stats["q2_retry_recovered"] += 1

        print(
            f"  [Stage 1 Pass2] 完了 ({time.time() - t_r0:.1f}s) | リトライ救済: {stats['q2_retry_recovered']:,}/{len(retry_queue):,} 件",
            flush=True,
        )

    stage2_targets: List[Dict[str, Any]] = []
    for rec in all_records:
        if rec.get("layer1_failed_rules") == ["Q2_PROMPT_TOO_LONG"]:
            continue
        l1_ok = bool(rec.get("layer1_ok"))
        l2_ok = bool(rec.get("layer2_ok"))
        l1_reason = (rec.get("layer1_failed_rules") or ["UNKNOWN"])[0]
        if l1_ok:
            stats["layer1_pass"] += 1
        else:
            stats[f"fail_l1_{l1_reason}"] += 1
        if l2_ok:
            stats["layer2_pass"] += 1
        else:
            stats["fail_layer2_q2_logprob"] += 1
        if l1_ok and l2_ok:
            stats["layer1_2_pass"] += 1

        if fast_funnel:
            if l1_ok and l2_ok:
                stage2_targets.append(rec)
        else:
            if rec.get("question") and rec.get("answer"):
                stage2_targets.append(rec)

    elapsed = time.time() - t0
    mode_label = "fast_funnel" if fast_funnel else "full_diagnostics"
    print(
        f"[Stage 1] 完了 ({elapsed:.1f}s, {mode_label}) -> Stage 2 (Reader) 計測対象: {len(stage2_targets):,} 件",
        flush=True,
    )
    cleanup_vllm_memory(llm)
    return stage2_targets, all_records, stats


# ==============================================================================
# Stage 4: 全フィルター最終判定統合
# ==============================================================================

def finalize_q2_records(
    all_records: List[Dict[str, Any]],
    use_reranker: bool,
) -> List[Dict[str, Any]]:
    """全 Q2 レコードに対して 5段階全フィルターの統合判定を付与し、合格レコードを返す。"""
    final_passed: List[Dict[str, Any]] = []

    for rec in all_records:
        rec.setdefault("evidence", "")
        rec.setdefault("question", "")
        rec.setdefault("answer", "")
        rec.setdefault("raw_answer", "")
        rec.setdefault("q2_mean_logprob", None)
        rec.setdefault("layer1_ok", False)
        rec.setdefault("layer1_failed_rules", [])
        rec.setdefault("layer2_ok", False)
        rec.setdefault("reader_pred", None)
        rec.setdefault("reader_em", None)
        rec.setdefault("reader_contained", None)
        rec.setdefault("reader_precision", None)
        rec.setdefault("reader_recall", None)
        rec.setdefault("reader_char_f1", None)
        rec.setdefault("reader_mean_logprob", None)
        rec.setdefault("l3_roundtrip_f1_ok", None)
        rec.setdefault("l3_reader_logprob_ok", None)
        rec.setdefault("layer3_ok", False)
        rec.setdefault("ruri_reranker_logit", None)
        rec.setdefault("ruri_reranker_score", None)
        rec.setdefault("layer4_ok", None)

        failed_filters: List[str] = []
        if not rec.get("prefilter_ok", False):
            failed_filters.extend(rec.get("prefilter_failed_rules", ["prefilter_ok"]))
        else:
            if not rec.get("layer1_ok", False):
                failed_filters.extend(rec.get("layer1_failed_rules", ["layer1_ok"]))
            if not rec.get("layer2_ok", False):
                failed_filters.append("layer2_q2_logprob")
            if rec.get("l3_roundtrip_f1_ok") is False:
                failed_filters.append("l3_roundtrip_f1_ok")
            if rec.get("l3_reader_logprob_ok") is False:
                failed_filters.append("l3_reader_logprob_ok")
            if rec.get("l3_roundtrip_f1_ok") is None:
                failed_filters.append("layer3_not_evaluated")
            if use_reranker:
                if rec.get("layer4_ok") is False:
                    failed_filters.append("layer4_reranker")
                elif rec.get("layer4_ok") is None:
                    failed_filters.append("layer4_not_evaluated")

        all_ok = len(failed_filters) == 0
        rec["failed_filters"] = failed_filters
        rec["all_filters_ok"] = all_ok
        rec["status"] = "PASS" if all_ok else "FAIL"
        rec["reject_reason"] = "OK" if all_ok else ", ".join(failed_filters)

        if all_ok:
            final_passed.append(rec)

    return final_passed


# ==============================================================================
# モデル自動検出
# ==============================================================================

def auto_find_q2_model(override: Optional[str] = None) -> str:
    if override and os.path.exists(override):
        return os.path.abspath(override)
    candidates = [
        "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/production_qag2_model/production_q2_merged_model",
        "g:/マイドライブ/generate_eval_data/Qwen-LoRA/production_qag2_model/production_q2_merged_model",
        "/content/production_qag2_model/production_q2_merged_model",
        "production_qag2_model/production_q2_merged_model",
        "/content/production_q2_model/production_q2_merged_model",
        "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/production_q2_model/production_q2_merged_model",
        "production_q2_model/production_q2_merged_model",
        "g:/マイドライブ/generate_eval_data/Qwen-LoRA/production_q2_model/production_q2_merged_model",
    ]
    for c in candidates:
        if os.path.exists(c):
            print(f"[*] 自動検出 (Q2-qwen Model): {os.path.abspath(c)}")
            return os.path.abspath(c)
    raise FileNotFoundError("Q2-qwen マージモデルが見つかりません。--q2_model_path で指定してください。")


# ==============================================================================
# セルフテスト (--self_test)
# ==============================================================================

def run_self_test() -> None:
    import tempfile

    print("=================================================================")
    print(" 🧪 【セルフテスト開始】 Step 2: Q2検索・生成検証・5段階統合判定")
    print("=================================================================")

    norm_q1s = [
        _extract_qa_fields({
            "chunk_id": 1,
            "clean_title": "ルーヴル美術館",
            "text": "ルーヴル美術館は、フランスのパリにある国立美術館である。",
            "evidence": "ルーヴル美術館は、フランスのパリにある国立美術館である。",
            "question": "ルーヴル美術館が所在する都市はどこですか？",
            "answer": "パリ",
        }),
        _extract_qa_fields({
            "chunk_id": 99,
            "clean_title": "手塚プロダクション",
            "text": "手塚プロダクションは『鉄腕アトム』を制作したスタジオである。",
            "evidence": "手塚プロダクションは『鉄腕アトム』を制作したスタジオである。",
            "question": "手塚プロダクションが制作したロボットアニメは何ですか？",
            "answer": "鉄腕アトム",
        }),
        _extract_qa_fields({
            "chunk_id": 100,
            "clean_title": "関西地方",
            "text": "京都は歴史的建造物が多い。",
            "evidence": "京都は歴史的建造物が多い。",
            "question": "関西地方で歴史的建造物が多い都市はどこですか？",
            "answer": "京都",
        }),
    ]

    with tempfile.TemporaryDirectory() as tmpd:
        jsonl_path = os.path.join(tmpd, "chunks-000.jsonl")
        test_chunks = [
            {"chunk_id": 10, "title": "パリ", "text": "パリはフランスの首都であり、政治・経済・文化の中心地である。現在のパリ市長はアンヌ・イダルゴが務めている。歴史的にも多くの芸術家や文学者が滞在した街として世界的に広く知られている。"},
            {"chunk_id": 11, "title": "東京", "text": "東京都は日本の首都圏の中心であり、多様な文化と経済活動が集積している。東京都の都庁は新宿区に位置しており、23の特別区などから構成される。日本国内外から多くの人々が訪れる大都市圏を形成している。"},
            {"chunk_id": 12, "title": "国産アニメ史", "text": "日本のアニメ産業において、1963年に放送が開始された『鉄腕アトム』は後の30分枠商業アニメのビジネスモデルを確立した。マーチャンダイジングを展開した点でも画期的な作品とされている。現在に至るまで日本のアニメーション文化に大きな影響を与えている。"},
            {"chunk_id": 13, "title": "フランスサッカー", "text": "パリ・サンジェルマンはフランスの首都を本拠地とする名門プロサッカークラブである。欧州の主要大会でも数多くのタイトル争いを繰り広げてきた強豪チームとして知られる。国内外から著名な選手が集うチームとして人気が高い。"},
        ]
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for tc in test_chunks:
                f.write(json.dumps(tc, ensure_ascii=False) + "\n")

        tasks, s_stats = search_chunks_for_q1_answers(norm_q1s, tmpd, chunks_per_q1=2)
        task_map = {t["raw_target_word"]: t for t in tasks}
        assert "パリ" in task_map and task_map["パリ"]["chunk_id"] == 10, f"Unexpected Paris task: {tasks}"
        assert "鉄腕アトム" in task_map and task_map["鉄腕アトム"]["target_word"] == "『鉄腕アトム』", f"Unexpected Atom task: {tasks}"
        assert "京都" not in task_map, f"'京都' must not match inside '東京都': {task_map.get('京都')}"
        _, df_stats = search_chunks_for_q1_answers(
            norm_q1s, tmpd, chunks_per_q1=2, max_bridge_df_ratio=0.20, min_chunks_for_df_filter=4
        )
        assert df_stats["skip_high_df_generic_bridge"] >= 1
        print(f"[PASS] Stage 0 高速Bigram検索・境界ガード・括弧解決・高DF除外: {len(tasks)} タスク ({dict(s_stats)})")

    # Stage 1 validate_q2_generated_output 統合確認
    c2_sample = "日本のアニメ産業において、1963年に放送が開始された『鉄腕アトム』は手塚治虫によって生み出された。"
    gen_ok = json.dumps({
        "根拠文": c2_sample,
        "質問": "1963年に放送が開始された『鉄腕アトム』を生み出した漫画家は誰ですか？",
        "答え": "手塚治虫",
    }, ensure_ascii=False)
    l1_res, parsed = validate_q2_generated_output("国産アニメ史", "『鉄腕アトム』", c2_sample, gen_ok)
    assert l1_res["layer1_ok"] is True and parsed is not None and parsed["答え"] == "手塚治虫"
    print(f"[PASS] Stage 1 L1検証統合: '{parsed['質問']}'")

    # Stage 4 finalize_q2_records 統合判定テスト
    recs = [
        {
            "chunk_id": 12,
            "clean_title": "国産アニメ史",
            "target_word": "『鉄腕アトム』",
            "prefilter_ok": True,
            "layer1_ok": True,
            "layer1_failed_rules": [],
            "layer2_ok": True,
            "l3_roundtrip_f1_ok": True,
            "l3_reader_logprob_ok": True,
            "layer3_ok": True,
            "layer4_ok": True,
        },
        {
            "chunk_id": 14,
            "clean_title": "テスト",
            "target_word": "パリ",
            "prefilter_ok": True,
            "layer1_ok": False,
            "layer1_failed_rules": ["TARGET_NO_PARTICLE_BOUNDARY"],
            "layer2_ok": False,
            "l3_roundtrip_f1_ok": False,
            "l3_reader_logprob_ok": True,
            "layer3_ok": False,
            "layer4_ok": False,
        },
    ]
    passed = finalize_q2_records(recs, use_reranker=True)
    assert len(passed) == 1 and passed[0]["chunk_id"] == 12
    assert set(recs[1]["failed_filters"]) == {
        "TARGET_NO_PARTICLE_BOUNDARY",
        "layer2_q2_logprob",
        "l3_roundtrip_f1_ok",
        "layer4_reranker",
    }
    print(f"[PASS] Stage 4 5段階最終判定統合 (合格={len(passed)}, 不合格理由={recs[1]['failed_filters']})")

    # extract_focused_q2_context 連続部分文字列保証テスト
    long_c2 = (
        "導入の第一文として、二十世紀初頭から戦間期にかけての日本における印刷出版文化の発展と商業漫画雑誌の黎明期に関する基礎的な背景事情を概説しておく。"
        "続く第二文では、当時の時代背景や関係者の動向、戦後復興期における出版業界と映像製作スタジオの再編過程、"
        "さらにはテレビ受像機の一般家庭への急速な普及に伴う放送枠の拡大と番組制作体制の近代化について極めて詳しく解説した長い前置き文章がここに続いている。"
        "さらに別の人物が別の年に行ったイベントや統計データなど、指定語を含まない記述が直前の文として配置されている。"
        "そして1963年に放送が開始された『鉄腕アトム』は手塚治虫によって生み出され、日本の商業アニメの礎を築いた。"
        "また後続のテレビ番組や劇場版作品群にも極めて多大な影響を与えたことが専門家の研究によって広く知られている。"
        "さらに海外放送や関連グッズ市場の拡大、キャラクター版権ビジネスの確立、後進の演出家や作画監督たちの育成システム整備など、"
        "文化面と産業面の双方で長期的な波及効果をもたらしたことが数多くの後世の研究文献および公的記録資料に詳細に記録されている。"
        "結びの文として、その後のデジタル制作技術への移行や国際的な評価の高まりに至るまでの一連の歴史的経緯についても補足的に言及されている。"
    )
    focused_win = extract_focused_q2_context(long_c2, "『鉄腕アトム』", window_sentences=1, max_chars=420)
    assert focused_win in long_c2 and "『鉄腕アトム』" in focused_win and len(focused_win) < len(long_c2), f"Unexpected focused_win: {focused_win}"

    # target_match_pos 引き継ぎテスト（先頭の境界NG一致を飛ばして有効位置を中心に切り出す）
    ambig_c2 = (
        "パリ・サンジェルマンはフランスの首都を本拠地とする名門サッカークラブであり、"
        "国内リーグや欧州大会で数々の優勝実績を誇る強豪チームとして世界中に多くのファンを抱えている。"
        "その後、長い歴史の中で数多くの名選手がこのクラブのユニフォームに袖を通し、クラブの伝統と競技水準をさらに高める役割を果たしてきた。"
        "こうした背景を踏まえても、都市としての国際的地位や文化政策の重要性は年々増しており、多くの国際機関や文化施設が集積する中枢となっている。"
        "2024年の大会期間中、パリは多様な文化イベントや都市交通の整備を主導し、世界各国から訪れる観光客や競技関係者を大規模に迎え入れた。"
        "さらに観光インフラの拡充や環境対策の推進も継続されており、今後の都市発展における重要な転換点として専門家の間でも高く評価されている。"
    )
    valid_pos = ambig_c2.index("パリは")
    pos_win = extract_focused_q2_context(ambig_c2, "パリ", window_sentences=0, max_chars=180, match_pos=valid_pos)
    assert "パリは" in pos_win and "パリ・サンジェルマン" not in pos_win, f"match_pos not respected: {pos_win}"

    # ラウンドロビン配分テスト（複数の Q1 に均等に 1 件ずつ配分されること）
    rr_q1s = [
        _extract_qa_fields({"chunk_id": 1, "clean_title": "施設A", "text": "x", "evidence": "x", "question": "q1?", "answer": "パリ"}),
        _extract_qa_fields({"chunk_id": 2, "clean_title": "人物B", "text": "y", "evidence": "y", "question": "q2?", "answer": "鉄腕アトム"}),
    ]
    rr_chunks = [
        {"chunk_id": 20, "title": "記事P1", "text": "パリはフランス共和国の中北部に位置する美しい都市である。数多くの歴史的建築物や観光名所が存在し、世界中の旅行者が毎年訪れる国際的な人気観光地として広く知られている。"},
        {"chunk_id": 21, "title": "記事P2", "text": "パリは古くから芸術の都として知られている。数多くの著名な美術館や博物館が市内に立ち並び、ヨーロッパ文化や近代美術の発信地として長い歴史と豊かな伝統を持っている。"},
        {"chunk_id": 22, "title": "記事A1", "text": "日本の商業アニメ史において『鉄腕アトム』は極めて重要な作品である。テレビ放送の黎明期から多くの視聴者に親しまれ、国内外の映像産業から現在も非常に高い評価を獲得している。"},
        {"chunk_id": 23, "title": "記事A2", "text": "手塚治虫が制作した『鉄腕アトム』は技術的にも画期的な作品である。後続の多くのアニメクリエイターたちにも多大な影響を与え、日本アニメーション文化の象徴的存在となった。"},
    ]
    rr_tasks, _ = search_chunks_for_q1_answers(rr_q1s, rr_chunks, chunks_per_q1=2, max_q2_tasks=2, seed=42)
    rr_targets = {t["raw_target_word"] for t in rr_tasks}
    assert len(rr_tasks) == 2 and rr_targets == {"パリ", "鉄腕アトム"}, f"Round-robin failed: {rr_tasks}"
    print(f"[PASS] Stage 0/1 指定語ウィンドウ抽出 & match_pos継承 & ラウンドロビン配分 (len {len(long_c2)} -> {len(focused_win)})")

    print("=================================================================")
    print(" 🎉 Step 2 セルフテスト全合格！")
    print("=================================================================")


# ==============================================================================
# メイン処理
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="Step 2: Generate & 5-Stage Filter Gold Q2 Dataset")
    parser.add_argument("--input_jsonl", type=str, default=None, help="Q1出力 (single_hop_gold_qa.jsonl)")
    parser.add_argument("--chunks_source", type=str, default=None, help="Wikipediaチャンクディレクトリまたはjsonlファイル")
    parser.add_argument("--q2_model_path", type=str, default=None, help="学習済み Q2-qwen マージモデルパス")
    parser.add_argument("--answerer_model_path", "--reader_model_path", dest="answerer_model_path", type=str, default=None, help="学習済み Answerer/Reader マージモデルパス")
    parser.add_argument("--output_dir", type=str, default="q2_gold_qa_out", help="出力ディレクトリ")
    parser.add_argument("--chunks_per_q1", type=int, default=10, help="1つのQ1あたりランダム抽出するチャンク数 (デフォルト: 10)")
    parser.add_argument("--max_q2_tasks", type=int, default=60000, help="Q2-qwen で生成する最大ユニークタスク数 (デフォルト: 60000)")
    parser.add_argument("--reservoir_body_cap", type=int, default=80, help="本文プールReservoir上限 (デフォルト: 80)")
    parser.add_argument("--reservoir_title_cap", type=int, default=30, help="タイトルプールReservoir上限 (デフォルト: 30)")
    parser.add_argument("--q2_retry_n", type=int, default=4, help="Stage 1 不合格タスクに対するリトライ生成サンプル数 (1で無効, デフォルト: 4)")
    parser.add_argument("--q2_retry_temp", type=float, default=0.7, help="Stage 1 リトライ生成温度 (デフォルト: 0.7)")
    parser.add_argument("--no_focused_context", action="store_true", help="指定語周辺ウィンドウ抽出を無効化し常にチャンク全文を入力")
    parser.add_argument("--max_bridge_df_ratio", type=float, default=0.01, help="コーパス全体での出現率がこの割合以上の汎用ブリッジ語を除外 (デフォルト: 0.01 = 上位1%%, 0で無効)")
    parser.add_argument("--seed", type=int, default=42, help="乱数シード")
    parser.add_argument("--min_q2_logprob", type=float, default=-0.25, help="第2層: Q2生成平均対数尤度しきい値")
    parser.add_argument("--min_answerer_f1", "--min_reader_f1", dest="min_answerer_f1", type=float, default=0.80, help="第3層: Answerer/Reader読解往復の文字F1しきい値")
    parser.add_argument("--min_answerer_logprob", "--min_reader_logprob", dest="min_answerer_logprob", type=float, default=-0.40, help="第3層: Answerer/Reader平均対数尤度しきい値")
    parser.add_argument("--use_reranker", action="store_true", help="第4層: Ruri v3 Reranker 検証を有効化")
    parser.add_argument("--min_reranker_score", type=float, default=0.65, help="第4層: Ruriスコアしきい値 (sigmoid後, デフォルト: 0.65)")
    parser.add_argument("--full_diagnostics", action="store_true", help="全件全層検査モード (L1/L2不合格品も以降で評価)")
    parser.add_argument("--fast_funnel", action="store_true", help="(デフォルト有効・互換用) 途中フィルター不合格品をスキップして高速実行")
    parser.add_argument("--self_test", action="store_true", help="GPU不要のセルフテストを実行")
    args = parser.parse_args()
    args.reader_model_path = args.answerer_model_path
    args.min_reader_f1 = args.min_answerer_f1
    args.min_reader_logprob = args.min_answerer_logprob

    if args.self_test:
        run_self_test()
        return

    fast_funnel = not args.full_diagnostics
    q1_path = auto_find_single_hop_input(args.input_jsonl)
    if not q1_path:
        raise FileNotFoundError("single_hop_gold_qa.jsonl が見つかりません。--input_jsonl で指定してください。")

    chunks_source = auto_find_chunks_source(args.chunks_source)
    if not chunks_source:
        raise FileNotFoundError("Wikipedia チャンクデータが見つかりません。--chunks_source で指定してください。")

    q2_model_path = auto_find_q2_model(args.q2_model_path)
    reader_model_path = auto_find_reader_model(args.answerer_model_path)
    os.makedirs(args.output_dir, exist_ok=True)

    runtime_cfg = get_vllm_runtime_config()
    print(f"[*] 実行GPU環境: {runtime_cfg.get('device_name', 'CPU')} (世代={runtime_cfg.get('arch_family')}, VRAM {runtime_cfg.get('mem_gb', 0)} GB, dtype={runtime_cfg['dtype']})")
    print(f"[*] フィルタ実行モード: {'高速漏斗スキップ (fast_funnel / 本番標準)' if fast_funnel else '全件全層検査 (full_diagnostics)'}")

    q1_raw_list = load_jsonl(q1_path)
    norm_q1s = []
    for r in q1_raw_list:
        q1 = _extract_qa_fields(r)
        rel = relativize_question(q1["question"], title1=q1["title"], bridge_entity=q1["answer"])
        ok_rel, _ = is_clean_relative_clause(rel, title1=q1["title"])
        if ok_rel and is_valid_bridge_answer(q1["answer"], q1["title"]):
            norm_q1s.append(q1)
    print(f"[*] 入力 Gold Q1: {len(q1_raw_list):,} 件 -> 連体修飾＆ブリッジ適格 Q1: {len(norm_q1s):,} 件")

    # Stage 0: Trie-Regex チャンク逆引き検索 + Pre-Filter
    q2_tasks, stats0 = search_chunks_for_q1_answers(
        valid_q1_list=norm_q1s,
        chunks_source=chunks_source,
        chunks_per_q1=args.chunks_per_q1,
        max_q2_tasks=args.max_q2_tasks,
        seed=args.seed,
        reservoir_body_cap=args.reservoir_body_cap,
        reservoir_title_cap=args.reservoir_title_cap,
        max_bridge_df_ratio=args.max_bridge_df_ratio,
    )
    print(f"[*] Q2 生成ターゲット (ユニークチャンク×指定語): {len(q2_tasks):,} 件")

    # Stage 1: Q2-qwen 生成 + 第1層 + 第2層
    stage2_targets, all_records, stats1 = run_q2_stage1_generation(
        q2_tasks=q2_tasks,
        q2_model_path=q2_model_path,
        min_q2_logprob=args.min_q2_logprob,
        runtime_cfg=runtime_cfg,
        fast_funnel=fast_funnel,
        use_focused_context=(not args.no_focused_context),
        q2_retry_n=args.q2_retry_n,
        q2_retry_temp=args.q2_retry_temp,
    )

    # Stage 2: 第3層 (QA Reader による Q2 単体読解往復検証 — Q1と共通関数を再利用)
    reranker_targets, stats2 = run_stage2_reader_roundtrip(
        targets=stage2_targets,
        reader_model_path=reader_model_path,
        min_reader_f1=args.min_answerer_f1,
        min_reader_logprob=args.min_answerer_logprob,
        runtime_cfg=runtime_cfg,
        fast_funnel=fast_funnel,
    )

    # Stage 3: 第4層 (オプション Ruri v3 Reranker — Q1と共通関数を再利用)
    stats3 = Counter()
    if args.use_reranker:
        stats3 = run_stage3_ruri_reranker(
            targets=reranker_targets,
            min_reranker_score=args.min_reranker_score,
            runtime_cfg=runtime_cfg,
        )

    # Stage 4: 全フィルター統合判定 & 保存
    final_passed = finalize_q2_records(all_records, use_reranker=args.use_reranker)

    gold_path = os.path.join(args.output_dir, "q2_gold_qa.jsonl")
    with open(gold_path, "w", encoding="utf-8") as f:
        for r in final_passed:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    diag_path = os.path.join(args.output_dir, "q2_all_candidates_diagnostics.jsonl")
    with open(diag_path, "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "mode": "fast_funnel" if fast_funnel else "full_diagnostics",
        "q1_input": q1_path,
        "input_q1_count": len(q1_raw_list),
        "bridge_eligible_q1_count": len(norm_q1s),
        "q2_tasks_generated": len(q2_tasks),
        "final_q2_gold_count": len(final_passed),
        "stage0_search_stats": dict(stats0),
        "stage1_stats": dict(stats1),
        "stage2_reader_stats": dict(stats2),
        "stage3_reranker_stats": dict(stats3),
    }
    summary_path = os.path.join(args.output_dir, "q2_filter_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    sync_outputs_to_drive(args.output_dir)

    print("\n=================================================================")
    print(" 🏆 Q2 Gold QA 5段階フィルタリング サマリー")
    print("=================================================================")
    print(f"適格 Q1 数            : {len(norm_q1s):,} / {len(q1_raw_list):,} 件")
    print(f"生成ターゲット Q2 数  : {len(q2_tasks):,} 件")
    print(f"第1・2層通過 (Q2+L2)  : {stats1.get('layer1_2_pass', 0):,} 件")
    print(f"第3層通過 (QA Reader) : {stats2.get('layer3_pass_all_evaluated', 0):,} 件")
    if args.use_reranker:
        print(f"第4層通過 (Ruri v3)   : {stats3.get('layer4_reranker_pass', 0):,} 件")
    print(f"👑 最終 Q2 Gold QA 数 : {len(final_passed):,} 件")
    print(f"保存先: {gold_path}")
    print("=================================================================\n")


if __name__ == "__main__":
    main()
