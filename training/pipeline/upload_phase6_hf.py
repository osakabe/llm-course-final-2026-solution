#!/usr/bin/env python3
"""
Phase 6 Production Hugging Face Uploader & T4 Submission Notebook Builder.

Uploads all three Phase 6 winning production artifacts to Hugging Face with
pinned commit revisions and compliant Model Cards:
  1. P2 Ruri Reranker  : best_ruri_reranker -> <namespace>/ruri-v3-reranker-310m-for-multihop
  2. P3 Q2 Generator   : merged_p3_q2_grpo_model (grpo_10) + dual_ltr_grpo_10/phase3_ltr_bundle.pkl
                         -> <namespace>/qwen3.5-0.8b-rag-q2-generator
  3. P1 Answerer       : merged_p1_grpo_model (config.json repaired to native Qwen3_5ForConditionalGeneration)
                         -> <namespace>/qwen3.5-0.8b-rag-answerer

Then updates `rag_baseline_phase5_hf.ipynb` -> `rag_baseline_phase6_hf.ipynb` with:
  - Pinned repo IDs + commit revisions for P2 Reranker, P3 Q2 + LTR bundle, P1 Answerer
  - Upgraded [step5.1 pipeline] matching Phase 6 E2E (42-feature Dual-LTR, ruri_weight=0.75,
    p1_prompt_title_cap=2, conditional_slot_rank_v2 nocap, slot_k5_hop_tail ordering, K=5)
  - Competition-locked [step7.2 generator] and [step8.1 generation] preserved byte-for-byte.

Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import argparse
from collections import Counter, defaultdict
import json
import os
import pickle
import shutil
import struct
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple


BASE_QWEN_ID = "Qwen/Qwen3.5-0.8B"
BASE_QWEN_REV = "2fc06364715b967f1860aea9cf38778875588b17"
BASE_RURI_RERANKER_ID = "cl-nagoya/ruri-v3-reranker-310m"
BASE_RURI_RERANKER_REV = "2c23c61a90583f0348880a2ffb2d7fd29e2d14f1"

DEFAULT_NAMESPACE = "haruaki-lab"
DEFAULT_RERANKER_REPO = f"{DEFAULT_NAMESPACE}/ruri-v3-reranker-310m-for-multihop"
DEFAULT_Q2_REPO = f"{DEFAULT_NAMESPACE}/qwen3.5-0.8b-rag-q2-generator"
DEFAULT_ANSWERER_REPO = f"{DEFAULT_NAMESPACE}/qwen3.5-0.8b-rag-answerer"

QWEN_LM_PREFIX = "model.language_model."
EXPECTED_QWEN_TENSOR_COUNT = 320


def resolve_first_existing(candidates: Sequence[str], kind: str, expect_dir: bool = True) -> str:
    for path in candidates:
        if not path:
            continue
        if expect_dir and os.path.isdir(path):
            return path
        if not expect_dir and os.path.isfile(path):
            return path
    raise FileNotFoundError(f"Could not locate {kind}. Checked: {list(candidates)}")


def read_safetensors_keys(path: str) -> List[str]:
    """Read tensor names directly from safetensors header without loading tensor weights."""
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
    return sorted(k for k in header.keys() if k != "__metadata__")


def validate_qwen_safetensors(model_dir: str, label: str) -> List[str]:
    sf_path = os.path.join(model_dir, "model.safetensors")
    if not os.path.isfile(sf_path):
        raise FileNotFoundError(f"[{label}] Missing model.safetensors in {model_dir}")
    keys = read_safetensors_keys(sf_path)
    lm_keys = [k for k in keys if k.startswith(QWEN_LM_PREFIX)]
    if not lm_keys:
        raise RuntimeError(
            f"[{label}] Expected '{QWEN_LM_PREFIX}*' keys in {sf_path}, got sample: {keys[:5]}"
        )
    if len(keys) != EXPECTED_QWEN_TENSOR_COUNT:
        print(
            f"[Warn] [{label}] Tensor count={len(keys)} (expected {EXPECTED_QWEN_TENSOR_COUNT}). "
            f"LM keys={len(lm_keys)}.",
            flush=True,
        )
    return keys


def fetch_base_qwen_config(base_config_path: Optional[str] = None) -> Dict[str, Any]:
    if base_config_path:
        with open(base_config_path, encoding="utf-8") as f:
            return json.load(f)
    from huggingface_hub import hf_hub_download

    token = get_hf_token(required=False)
    cfg_path = hf_hub_download(
        repo_id=BASE_QWEN_ID,
        filename="config.json",
        revision=BASE_QWEN_REV,
        token=token,
    )
    with open(cfg_path, encoding="utf-8") as f:
        return json.load(f)


def repair_qwen_conditional_config(
    src_cfg: Dict[str, Any],
    base_cond_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Wrap Qwen3_5ForCausalLM text config into native Qwen3_5ForConditionalGeneration config."""
    if base_cond_cfg.get("architectures") != ["Qwen3_5ForConditionalGeneration"]:
        raise ValueError(
            f"Base config must be Qwen3_5ForConditionalGeneration, got: {base_cond_cfg.get('architectures')}"
        )

    out_cfg = json.loads(json.dumps(base_cond_cfg))
    if src_cfg.get("architectures") == ["Qwen3_5ForConditionalGeneration"] and "text_config" in src_cfg:
        trained_text = dict(src_cfg["text_config"])
    else:
        trained_text = {
            k: v for k, v in src_cfg.items() if k not in {"architectures", "transformers_version"}
        }

    merged_text = dict(out_cfg.get("text_config", {}))
    merged_text.update(trained_text)
    merged_text["model_type"] = "qwen3_5_text"
    out_cfg["text_config"] = merged_text
    out_cfg["architectures"] = ["Qwen3_5ForConditionalGeneration"]
    out_cfg["model_type"] = "qwen3_5"
    out_cfg["tie_word_embeddings"] = bool(merged_text.get("tie_word_embeddings", True))
    return out_cfg


def normalize_tokenizer_config(dst_dir: str) -> None:
    tok_cfg_path = os.path.join(dst_dir, "tokenizer_config.json")
    if not os.path.isfile(tok_cfg_path):
        return
    with open(tok_cfg_path, encoding="utf-8") as f:
        tok_cfg = json.load(f)
    if tok_cfg.get("is_local") is not False:
        tok_cfg["is_local"] = False
        with open(tok_cfg_path, "w", encoding="utf-8") as f:
            json.dump(tok_cfg, f, ensure_ascii=False, indent=2)


def copy_model_artifacts(src_dir: str, dst_dir: str, extra_files: Optional[Sequence[Tuple[str, str]]] = None) -> None:
    if os.path.isdir(dst_dir):
        shutil.rmtree(dst_dir)
    os.makedirs(dst_dir, exist_ok=True)
    for fname in sorted(os.listdir(src_dir)):
        src_path = os.path.join(src_dir, fname)
        if not os.path.isfile(src_path):
            continue
        if fname.endswith(".tmp") or fname.startswith("events."):
            continue
        shutil.copy2(src_path, os.path.join(dst_dir, fname))
    if extra_files:
        for src_path, dst_name in extra_files:
            shutil.copy2(src_path, os.path.join(dst_dir, dst_name))


def inspect_and_validate_ltr_bundle(bundle_path: str) -> Dict[str, Any]:
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)
    required = {"scaler", "lr_supp", "lr_prim", "gb_supp", "gb_prim", "slot_config"}
    missing = sorted(required - set(bundle.keys()))
    if missing:
        raise RuntimeError(f"LTR bundle missing required keys {missing}: {bundle_path}")
    n_feats = getattr(bundle["scaler"], "n_features_in_", None)
    if n_feats != 42:
        raise RuntimeError(f"Expected 42 LTR features in scaler, got {n_feats}")
    slot_cfg = bundle.get("slot_config", {})
    ew = bundle.get("ensemble_weights", {})
    return {
        "n_features": int(n_feats),
        "ruri_weight": float(slot_cfg.get("ruri_weight", 0.75)),
        "slot_config": dict(slot_cfg),
        "ensemble_weights": dict(ew),
        "has_lgb_ranker": bundle.get("lgb_ranker") is not None,
    }


def build_p2_reranker_readme(repo_id: str) -> str:
    return f"""---
base_model: {BASE_RURI_RERANKER_ID}
library_name: transformers
license: apache-2.0
language:
- ja
tags:
- llm-course-final-2026
- rag
- reranker
- multi-hop-qa
- modernbert
---

# Ruri-v3-Reranker-310m Multi-Hop RAG Adaptation (Phase 6-P2)

Fine-tuned `{BASE_RURI_RERANKER_ID}` cross-encoder reranker adapted for two-pass Japanese multi-hop RAG (both Pass-1 question retrieval and Pass-2 follow-up query retrieval).

## Base Model
- `{BASE_RURI_RERANKER_ID}` (revision `{BASE_RURI_RERANKER_REV}`, License: Apache-2.0)

## Training Summary
- Training / Validation split: `49,876` train groups / `1,000` val groups (`pass1: 34,306`, `pass2: 15,570`, totaling `1,114,760` scored pairs) built with zero article, chunk, or question overlap against the held-out 1,200-query evaluation split.
- False-negative filtering & hard negative mining: `174,393` latent false negatives removed using two-teacher scoring (`0.55 * z(Ruri) + 0.45 * z(BGE)`) plus answer/bridge-entity text matching.
- Objective: Compound Listwise InfoNCE + Pairwise MarginMSE (`alpha_mse=0.5`, `teacher_scale=2.0`), BF16 full fine-tuning (`lr=2e-5`, best checkpoint at step `2,750 / 6,235`).
- Validation improvement (`1,000` groups): `val_top1_acc` `0.677 -> 0.754`, `val_mrr` `0.75308 -> 0.80454`.

## End-to-End Evaluation (with Phase 6 P3 Q2 + Dual-LTR + P1 Answerer on `rag_eval_1200`)
- Overall EM: **0.7783** | Overall Char-F1: **0.8416** | Primary Chunk Acc: **0.7558** | Supporting Chunk Hit: **0.7750**

## Datasets & Attribution (License Notice)
1. **Competition Distributed Wikipedia Chunks (`bumbuboon/llm-course-final-2026`)** — Japanese Wikipedia derived; License: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Used to build zero-leakage retrieval pools and hard negatives.
2. **JaQuAD** (https://github.com/SkelterLabsInc/JaQuAD) — License: CC BY-SA 3.0 Unported (https://creativecommons.org/licenses/by-sa/3.0/). Used to train Phase 1 QA/Q2/Answerer generators that synthesized the Wikipedia QA pool.
3. **JSQuAD (JGLUE)** (https://github.com/yahoojapan/JGLUE) — License: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Used alongside JaQuAD to train the Phase 1 synthetic QA/Q2/Answerer models.
4. **JEMHopQA** (https://github.com/aiishoya/JEMHopQA) — License: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Used solely for perplexity threshold calibration (`p95=264.93`) during synthetic multi-hop filtering; no JEMHopQA samples were added to training sets.

## Repository
- Model ID: `{repo_id}`
"""


def build_p3_q2_readme(repo_id: str, ltr_meta: Dict[str, Any]) -> str:
    rw = ltr_meta["ruri_weight"]
    ew = ltr_meta["ensemble_weights"]
    sc = ltr_meta["slot_config"]
    return f"""---
base_model: {BASE_QWEN_ID}
library_name: transformers
license: apache-2.0
language:
- ja
tags:
- llm-course-final-2026
- rag
- multi-hop-qa
- query-generation
- grpo
- qwen3.5
---

# Qwen3.5-0.8B 2-Pass Q2 Generator (GRPO) & Dual-LTR Bundle (Phase 6-P3)

Fine-tuned `{BASE_QWEN_ID}` model that inspects Pass-1 top-4 chunks (`p1_prompt_title_cap=2`) and either emits `"NONE"` (when sufficient evidence is already present) or generates one targeted Japanese Pass-2 retrieval query, bundled with `phase3_ltr_bundle.pkl` (42-feature Dual-Pass LTR ranker).

## Base Model
- `{BASE_QWEN_ID}` (revision `{BASE_QWEN_REV}`, License: Apache-2.0)

## Training Summary
- **Stage 1 (SFT)**: LoRA `r=16, alpha=32`, target-only loss checkpoint (`best_target_step=1410`, `val_target_loss=0.10441`).
- **Stage 2 (GRPO)**: Trained on `1,504` rollout-variance queries (`200` title-disjoint val queries) with Top-4 clean coverage filtering and online GPU BM25 Pass-2 retrieval rewards (`best_step=150`, `val_reward: 0.4743 -> 0.5333`, `val_none_acc: 0.6500 -> 0.8875`, `val_fmt_ok: 0.9000 -> 0.9650`).
- **Bundled Dual-LTR (`phase3_ltr_bundle.pkl`)**:
  - `42` engineered Pass-1/Pass-2 cross-pass & title-group features (`ruri_weight={rw:.2f}`, `bge_weight={1.0 - rw:.2f}`).
  - Blend weights: `lr={ew.get('lr', 0.4)}`, `gb={ew.get('gb', 0.2)}`, `lgb_ranker={ew.get('lgb_ranker', 0.4)}`.
  - Slot config: `h1_slots={sc.get('h1_slots', 3)}`, `h2_slots={sc.get('h2_slots', 3)}`, `max_per_title={sc.get('max_per_title', 0)}`.
  - Retrieval recall (`rag_eval_1200`, active Pass-2 `248/1200`, `none_rate=0.7933`): `ov_both@7=0.9042`, `bs_both@7=0.7200`.

## End-to-End Evaluation (`slot_k5_hop_tail` with Phase 6 P2 + P1 on `rag_eval_1200`)
- Overall EM: **0.7783** | Overall Char-F1: **0.8416** | `all_2hop` EM: **0.7712** | `single_hop` EM: **0.7925** | `bridge_strict` EM: **0.4900**

## Datasets & Attribution (License Notice)
1. **Competition Distributed Wikipedia Chunks (`bumbuboon/llm-course-final-2026`)** — Japanese Wikipedia derived; License: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/).
2. **JaQuAD** (https://github.com/SkelterLabsInc/JaQuAD) — License: CC BY-SA 3.0 Unported (https://creativecommons.org/licenses/by-sa/3.0/).
3. **JSQuAD (JGLUE)** (https://github.com/yahoojapan/JGLUE) — License: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/).
4. **JEMHopQA** (https://github.com/aiishoya/JEMHopQA) — License: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/), used solely for perplexity threshold calibration (`p95=264.93`); no JEMHopQA samples were added to training sets.

## Repository
- Model ID: `{repo_id}`
"""


def build_p1_answerer_readme(repo_id: str) -> str:
    return f"""---
base_model: {BASE_QWEN_ID}
library_name: transformers
license: apache-2.0
language:
- ja
tags:
- llm-course-final-2026
- rag
- multi-hop-qa
- grpo
- qwen3.5
---

# Qwen3.5-0.8B Multi-Hop JSON RAG Answerer (Phase 6-P1 GRPO)

Fine-tuned `{BASE_QWEN_ID}` RAG Answerer trained with real-pipeline SFT + rollout-verified GRPO to answer single-hop and multi-hop Japanese questions from retrieved Wikipedia chunks and output strict JSON (`{{"answer": "...", "chunk_id": <int|null>}}`).

## Base Model
- `{BASE_QWEN_ID}` (revision `{BASE_QWEN_REV}`, License: Apache-2.0)

## Training Summary
- **Stage 1 (CID-Weighted SFT)**: `20,092` train / `1,000` val real-pipeline queries (`p1_answerer_data_v2`, GDN-aligned evidence ordering, ~10% unanswerable relabeling, `cid_loss_weight=1.5`, `r=16, alpha=32`, best step `2,508`, `val_weighted_loss=0.05826`).
- **Stage 2 (GRPO)**: `1,499` train / `200` val high-variance queries optimizing exact-match, F1, primary `chunk_id` attribution, and valid JSON formatting (`best_step=150`, `val_reward: 0.3748 -> 0.5139`, `val_em: 0.4700 -> 0.5650`, `val_cid_acc: 0.4350 -> 0.5650`).
- **Serving Compatibility**: Native `Qwen3_5ForConditionalGeneration` `config.json` verified for stock `vllm==0.26.0` (`limit_mm_per_prompt={{"image": 0, "video": 0}}`, `structured_outputs`, `enable_thinking=False`).

## End-to-End Evaluation (`slot_k5_hop_tail` with Phase 6 P2 + P3 on `rag_eval_1200`)
- Overall EM: **0.7783** | Overall Char-F1: **0.8416** | Valid JSON: **1.0000**
- Primary Chunk Acc: **0.7558** | Supporting Chunk Hit: **0.7750**
- Breakdown EM: `single_hop` **0.7925** | `all_2hop` **0.7712** | `bridge_normal` **0.7063** | `bridge_relational` **0.8000** | `bridge_strict` **0.4900** | `comparison_cross_date` **0.9500** | `comparison_same_pred` **0.9200**

## Datasets & Attribution (License Notice)
1. **Competition Distributed Wikipedia Chunks (`bumbuboon/llm-course-final-2026`)** — Japanese Wikipedia derived; License: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/).
2. **JaQuAD** (https://github.com/SkelterLabsInc/JaQuAD) — License: CC BY-SA 3.0 Unported (https://creativecommons.org/licenses/by-sa/3.0/).
3. **JSQuAD (JGLUE)** (https://github.com/yahoojapan/JGLUE) — License: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/).
4. **JEMHopQA** (https://github.com/aiishoya/JEMHopQA) — License: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/), used solely for perplexity threshold calibration (`p95=264.93`); no external QA datasets were mixed into P1 training splits.

## Repository
- Model ID: `{repo_id}`
"""


def stage_p2_reranker(src_dir: str, stage_dir: str, repo_id: str) -> Dict[str, Any]:
    cfg_path = os.path.join(src_dir, "config.json")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"Missing P2 reranker config.json in {src_dir}")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    if cfg.get("architectures") != ["ModernBertForSequenceClassification"]:
        raise RuntimeError(f"Unexpected P2 reranker architecture: {cfg.get('architectures')}")
    sf_path = os.path.join(src_dir, "model.safetensors")
    if not os.path.isfile(sf_path):
        raise FileNotFoundError(f"Missing model.safetensors in {src_dir}")
    sf_keys = read_safetensors_keys(sf_path)

    copy_model_artifacts(src_dir, stage_dir)
    normalize_tokenizer_config(stage_dir)
    with open(os.path.join(stage_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(build_p2_reranker_readme(repo_id))
    return {"architectures": cfg.get("architectures"), "num_tensors": len(sf_keys)}


def stage_p3_q2_generator(src_dir: str, ltr_bundle_path: str, stage_dir: str, repo_id: str) -> Dict[str, Any]:
    sf_keys = validate_qwen_safetensors(src_dir, "P3-Q2")
    ltr_meta = inspect_and_validate_ltr_bundle(ltr_bundle_path)
    copy_model_artifacts(src_dir, stage_dir, extra_files=[(ltr_bundle_path, "phase3_ltr_bundle.pkl")])
    normalize_tokenizer_config(stage_dir)
    with open(os.path.join(stage_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(build_p3_q2_readme(repo_id, ltr_meta))
    return {"num_tensors": len(sf_keys), **ltr_meta}


def stage_p1_answerer(
    src_dir: str,
    stage_dir: str,
    repo_id: str,
    base_cond_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    sf_keys = validate_qwen_safetensors(src_dir, "P1-Answerer")
    with open(os.path.join(src_dir, "config.json"), encoding="utf-8") as f:
        src_cfg = json.load(f)
    repaired_cfg = repair_qwen_conditional_config(src_cfg, base_cond_cfg)
    if repaired_cfg.get("architectures") != ["Qwen3_5ForConditionalGeneration"]:
        raise RuntimeError("Repaired Answerer config failed architecture validation")

    copy_model_artifacts(src_dir, stage_dir)
    with open(os.path.join(stage_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(repaired_cfg, f, ensure_ascii=False, indent=2)
    normalize_tokenizer_config(stage_dir)
    with open(os.path.join(stage_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(build_p1_answerer_readme(repo_id))
    return {
        "num_tensors": len(sf_keys),
        "architectures": repaired_cfg.get("architectures"),
        "model_type": repaired_cfg.get("model_type"),
    }


def get_hf_token(explicit: str = "", required: bool = True) -> Optional[str]:
    token = explicit.strip() or os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN")
    if not token:
        try:
            from google.colab import userdata
            token = userdata.get("HF_WRITE_TOKEN") or userdata.get("HF_TOKEN")
        except Exception:
            token = None
    if not token:
        try:
            from huggingface_hub import get_token
            token = get_token()
        except Exception:
            token = None
    if required and not token:
        raise RuntimeError("HF write token not found. Pass --hf_token or set HF_WRITE_TOKEN.")
    return token


def upload_folder_to_hf(api: Any, local_dir: str, repo_id: str, commit_message: str, private: bool = False) -> str:
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=private)
    try:
        info = api.upload_folder(
            folder_path=local_dir,
            repo_id=repo_id,
            repo_type="model",
            commit_message=commit_message,
            delete_patterns="*",
        )
    except TypeError:
        info = api.upload_folder(
            folder_path=local_dir,
            repo_id=repo_id,
            repo_type="model",
            commit_message=commit_message,
        )
    rev = getattr(info, "oid", None) or api.model_info(repo_id).sha
    print(f"[Uploaded] https://huggingface.co/{repo_id} @ {rev}", flush=True)
    return rev


PHASE6_STEP5_PIPELINE_SOURCE = '''# [step5.1 pipeline]
# Phase 6 Production Two-Pass RAG + 42-Feature Dual-LTR (ruri_weight=0.75) + slot_k5_hop_tail
from collections import Counter, defaultdict
import gc
import pickle
import re
import time
import numpy as np
import torch

W_RRF = {"bm25": 2.2, "bge": 1.3, "ruri": 1.0, "qwen": 1.0}
PASS2_TOP_K = 60
PASS2_RERANK_CANDIDATES = 60
P1_PROMPT_TITLE_CAP = 2
GDN_ORDER_MODE = "hop_tail_adjacent"

Q2_INSTRUCTION = (
    "質問に答えるために、1回目の検索結果（上位チャンク）を踏まえて、"
    "不足している情報を補うための2回目の検索クエリを1つだけ生成してください。"
    "上位チャンクにすでに必要な情報がすべて揃っている場合は「NONE」とだけ出力してください。"
)


def _format_q2_prompt(question, top_chunks):
    lines = []
    for i, c in enumerate(top_chunks, 1):
        title = (c.get("title") or "").strip()
        text = (c.get("text") or "").strip()[:360]
        lines.append(f"[{i}] {title}\\n{text}")
    return f"{Q2_INSTRUCTION}\\n\\n# 質問\\n{question}\\n\\n# 1回目の検索結果（上位チャンク）\\n" + "\\n\\n".join(lines)


def _normalize_q2(raw_text):
    lines = [ln.strip() for ln in (raw_text or "").splitlines() if ln.strip()]
    s = lines[0] if lines else "NONE"
    up = s.upper()
    if not s or up == "NONE" or up.startswith("NONE ") or ("不要" in s and len(s) <= 8):
        return "NONE"
    return s


def _weighted_rrf(results_by_retriever, weights, k=RRF_K):
    scores = defaultdict(float)
    for rname, lst in results_by_retriever.items():
        w = float(weights.get(rname, 1.0))
        for rank, (cid, _) in enumerate(lst, 1):
            scores[int(cid)] += w / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def _z_map(score_map):
    if not score_map:
        return {}
    vals = np.array(list(score_map.values()), dtype=np.float64)
    mean = float(vals.mean())
    std = float(vals.std()) or 1.0
    return {k: (v - mean) / std for k, v in score_map.items()}


def _z_arr(arr):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        return arr
    std = float(arr.std())
    return np.zeros_like(arr) if std < 1e-9 else (arr - float(arr.mean())) / std


def _safe_tok_set(text):
    toks = re.findall(r"[A-Za-z0-9]+|[一-龥々ヶ]{2,}|[ァ-ヴー]{2,}", text or "")
    if toks:
        return set(toks)
    cleaned = re.sub(r"\\s+", "", text or "")
    if len(cleaned) < 2:
        return set(cleaned)
    return {cleaned[i:i + 2] for i in range(len(cleaned) - 1)}


def _pick_p1_top4_for_q2(ranked_p1, chunk_map, title_cap=P1_PROMPT_TITLE_CAP):
    if title_cap <= 0:
        return list(ranked_p1[:4])
    top4, t_cnt = [], Counter()
    for c in ranked_p1:
        t = (chunk_map.get(c, {}).get("title") or "")
        if t and t_cnt[t] >= title_cap:
            continue
        top4.append(c)
        if t:
            t_cnt[t] += 1
        if len(top4) >= 4:
            break
    if len(top4) < 4:
        for c in ranked_p1:
            if c not in top4:
                top4.append(c)
                if len(top4) >= 4:
                    break
    return top4


def _generate_q2_queries(model_path, prompts, batch_size=16, max_new_tokens=48):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, revision=globals().get("Q2_MODEL_REVISION"))
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    device = pick_device()
    dtype = torch.float32 if device == "cpu" else torch.float16
    mdl = AutoModelForCausalLM.from_pretrained(
        model_path, revision=globals().get("Q2_MODEL_REVISION"), dtype=dtype
    ).to(device).eval()

    formatted = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        try:
            formatted.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        except TypeError:
            formatted.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    order = sorted(range(len(formatted)), key=lambda i: len(formatted[i]))
    outputs = [""] * len(formatted)
    with torch.inference_mode():
        for i in range(0, len(order), batch_size):
            idxs = order[i:i + batch_size]
            enc = tok([formatted[k] for k in idxs], padding=True, truncation=True, max_length=1536, return_tensors="pt").to(device)
            in_len = enc["input_ids"].shape[1]
            gen_ids = mdl.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
            for b_i, orig_idx in enumerate(idxs):
                outputs[orig_idx] = _normalize_q2(tok.decode(gen_ids[b_i, in_len:], skip_special_tokens=True))
    del mdl, tok
    free_gpu()
    return outputs


def _build_42_features_for_query(
    rows,
    ruri_weight=0.75,
):
    n = len(rows)
    w_r = float(ruri_weight)
    w_b = 1.0 - w_r
    cids = np.array([int(r["chunk_id"]) for r in rows], dtype=np.int64)
    p2_act = np.array([float(r["pass2_active"]) for r in rows], dtype=np.float64)
    p1_rrf = np.array([float(r["p1_rrf"]) for r in rows], dtype=np.float64)
    p2_rrf = np.array([float(r["p2_rrf"]) for r in rows], dtype=np.float64)
    p1_rrf_z = _z_arr(p1_rrf)
    p2_rrf_z = _z_arr(p2_rrf) if p2_act[0] > 0.5 else np.zeros(n, dtype=np.float64)
    p1_hits = np.array([float(r["p1_hit_count"]) for r in rows], dtype=np.float64)
    p2_hits = np.array([float(r["p2_hit_count"]) for r in rows], dtype=np.float64)

    p1_rraw = np.clip(np.array([float(r.get("p1_rerank_ruri_raw", -15.0)) for r in rows], dtype=np.float64), -15.0, 20.0)
    p1_braw = np.clip(np.array([float(r.get("p1_rerank_bge_raw", -15.0)) for r in rows], dtype=np.float64), -15.0, 20.0)
    p1_rb_raw = w_r * p1_rraw + w_b * p1_braw
    p1_rz = np.array([float(r["p1_rerank_ruri_z"]) for r in rows], dtype=np.float64)
    p1_bz = np.array([float(r["p1_rerank_bge_z"]) for r in rows], dtype=np.float64)
    p1_rb = w_r * p1_rz + w_b * p1_bz
    p1_max = np.maximum(p1_rz, p1_bz)
    p1_min = np.minimum(p1_rz, p1_bz)
    s_p1 = np.sort(p1_rb)[::-1]
    t1_p1 = s_p1[0] if n >= 1 else 0.0
    t2_p1 = s_p1[1] if n >= 2 else t1_p1
    p1_gap1 = p1_rb - t1_p1
    p1_gap2 = p1_rb - t2_p1
    p1_rr = 1.0 / (np.argsort(np.argsort(-p1_rb)) + 1.0)

    p2_rraw_orig = np.array([float(r.get("p2_rerank_ruri_raw", -99.0)) for r in rows], dtype=np.float64)
    p2_rraw = np.clip(p2_rraw_orig, -15.0, 20.0)
    p2_braw = np.clip(np.array([float(r.get("p2_rerank_bge_raw", -15.0)) for r in rows], dtype=np.float64), -15.0, 20.0)
    p2_rb_raw = w_r * p2_rraw + w_b * p2_braw
    p2_rz = np.array([float(r["p2_rerank_ruri_z"]) for r in rows], dtype=np.float64)
    p2_bz = np.array([float(r["p2_rerank_bge_z"]) for r in rows], dtype=np.float64)
    p2_rb = w_r * p2_rz + w_b * p2_bz
    p2_max = np.maximum(p2_rz, p2_bz)

    if p2_act[0] > 0.5:
        s_p2 = np.sort(p2_rb)[::-1]
        t1_p2 = s_p2[0] if n >= 1 else 0.0
        p2_gap1 = p2_rb - t1_p2
        p2_rr = 1.0 / (np.argsort(np.argsort(-p2_rb)) + 1.0)
        max_rb = np.maximum(p1_rb, p2_rb)
        max_rb_raw = np.maximum(p1_rb_raw, p2_rb_raw)
        mean_rb = 0.5 * (p1_rb + p2_rb)
        p2_minus_p1 = p2_rb - p1_rb
        is_p2_spec = ((p2_rb > 0.5) & (p1_rb < 0.0)).astype(np.float64)
        valid_p2_raw = p2_rraw_orig[p2_rraw_orig > -50.0]
        p2_max_ruri_raw = float(np.max(valid_p2_raw)) if valid_p2_raw.size > 0 else -99.0
    else:
        p2_rraw, p2_braw, p2_rb_raw = p1_rraw.copy(), p1_braw.copy(), p1_rb_raw.copy()
        p2_rz, p2_bz, p2_rb, p2_max = p1_rz.copy(), p1_bz.copy(), p1_rb.copy(), p1_max.copy()
        p2_gap1, p2_rr = p1_gap1.copy(), p1_rr.copy()
        max_rb, max_rb_raw, mean_rb = p1_rb.copy(), p1_rb_raw.copy(), p1_rb.copy()
        p2_minus_p1 = np.zeros(n, dtype=np.float64)
        is_p2_spec = np.zeros(n, dtype=np.float64)
        p2_max_ruri_raw = -99.0

    w_title_rank = np.array([float(r["within_title_rank"]) for r in rows], dtype=np.float64)
    same_t_cnt = np.array([float(r["same_title_count"]) for r in rows], dtype=np.float64)
    q1_ov = np.array([float(r["q1_tok_overlap"]) for r in rows], dtype=np.float64)
    q2_ov = np.array([float(r["q2_tok_overlap"]) for r in rows], dtype=np.float64)
    max_ov = np.maximum(q1_ov, q2_ov)
    t_in_q1 = np.array([float(r["title_in_q1"]) for r in rows], dtype=np.float64)
    t_in_q2 = np.array([float(r["title_in_q2"]) for r in rows], dtype=np.float64)
    t_in_p1_top2 = np.array([float(r["title_in_p1_top2_text"]) for r in rows], dtype=np.float64)
    ent_jacc = np.array([float(r["entity_jaccard_p1_top1"]) for r in rows], dtype=np.float64)
    tlen_log = np.log1p(np.maximum(0.0, np.array([float(r["text_len"]) for r in rows], dtype=np.float64)))
    title_ids = np.array([int(r["title_group_id"]) for r in rows], dtype=np.int64)

    X_q = np.column_stack([
        p2_act, p1_rrf, p1_rrf_z, p2_rrf, p2_rrf_z,
        p1_hits, p2_hits,
        p1_rraw, p1_braw, p1_rb_raw,
        p1_rz, p1_bz, p1_rb, p1_max, p1_min, p1_gap1, p1_gap2, p1_rr,
        p2_rraw, p2_braw, p2_rb_raw,
        p2_rz, p2_bz, p2_rb, p2_max, p2_gap1, p2_rr,
        max_rb, max_rb_raw, mean_rb, p2_minus_p1, is_p2_spec,
        w_title_rank, same_t_cnt,
        q1_ov, q2_ov, max_ov, t_in_q1, t_in_q2, t_in_p1_top2, ent_jacc, tlen_log,
    ])
    aux = {
        "pass2_active": bool(p2_act[0] > 0.5),
        "p1_rb": p1_rb,
        "p2_rb": p2_rb,
        "title_ids": title_ids,
        "p2_max_ruri_raw": p2_max_ruri_raw,
        "p1_top1_gap": float(t1_p1 - t2_p1),
    }
    return cids, X_q, aux


def _score_ltr_bundle(bundle, X_q):
    X_qs = bundle["scaler"].transform(X_q)
    s_lr = (
        0.70 * _z_arr(bundle["lr_supp"].predict_proba(X_qs)[:, 1])
        + 0.30 * _z_arr(bundle["lr_prim"].predict_proba(X_qs)[:, 1])
    )
    s_gb = (
        0.70 * _z_arr(bundle["gb_supp"].predict_proba(X_q)[:, 1])
        + 0.30 * _z_arr(bundle["gb_prim"].predict_proba(X_q)[:, 1])
    )
    ew = bundle.get("ensemble_weights") or {"lr": 0.4, "gb": 0.2, "lgb_ranker": 0.4}
    total = float(ew.get("lr", 0.45)) * s_lr + float(ew.get("gb", 0.55)) * s_gb
    lgb_ranker = bundle.get("lgb_ranker")
    if lgb_ranker is not None and float(ew.get("lgb_ranker", 0.0)) > 0.0:
        total = total + float(ew["lgb_ranker"]) * _z_arr(lgb_ranker.predict(X_q))
    cb_ranker = bundle.get("cb_ranker")
    if cb_ranker is not None and float(ew.get("cb_ranker", 0.0)) > 0.0:
        total = total + float(ew["cb_ranker"]) * _z_arr(cb_ranker.predict(X_q))
    return total


def _conditional_slot_rank(cids, ltr_score, aux, h1_slots=3, h2_slots=3, max_per_title=0, adaptive_p2_thresh=None):
    n = len(cids)
    title_ids = aux.get("title_ids")
    if title_ids is None:
        title_ids = np.arange(-1, -n - 1, -1, dtype=np.int64)

    def _can_pick(j, title_cnt):
        if max_per_title is None or max_per_title <= 0:
            return True
        tid = int(title_ids[j])
        return tid < 0 or title_cnt[tid] < max_per_title

    def _mark(j, sel, seen, title_cnt):
        sel.append(j)
        seen.add(j)
        tid = int(title_ids[j])
        if tid >= 0:
            title_cnt[tid] += 1

    sel, seen, title_cnt = [], set(), defaultdict(int)
    if not aux["pass2_active"]:
        for j in np.argsort(-ltr_score):
            j = int(j)
            if j not in seen and _can_pick(j, title_cnt):
                _mark(j, sel, seen, title_cnt)
        for j in np.argsort(-ltr_score):
            j = int(j)
            if j not in seen:
                sel.append(j)
                seen.add(j)
        return [int(cids[j]) for j in sel]

    eff_h2 = h2_slots
    if adaptive_p2_thresh is not None:
        p2_raw = aux.get("p2_max_ruri_raw", -99.0)
        if p2_raw > -50.0 and p2_raw < adaptive_p2_thresh:
            eff_h2 = max(1, h2_slots - 2)

    s1_blend = 0.65 * _z_arr(ltr_score) + 0.35 * _z_arr(aux["p1_rb"])
    s2_blend = 0.65 * _z_arr(ltr_score) + 0.35 * _z_arr(aux["p2_rb"])

    p1_picked = 0
    for j in np.argsort(-s1_blend):
        if p1_picked >= h1_slots:
            break
        j = int(j)
        if j not in seen and _can_pick(j, title_cnt):
            _mark(j, sel, seen, title_cnt)
            p1_picked += 1

    p2_picked = 0
    for j in np.argsort(-s2_blend):
        if p2_picked >= eff_h2:
            break
        j = int(j)
        if j not in seen and _can_pick(j, title_cnt):
            _mark(j, sel, seen, title_cnt)
            p2_picked += 1

    for j in np.argsort(-ltr_score):
        j = int(j)
        if j not in seen and _can_pick(j, title_cnt):
            _mark(j, sel, seen, title_cnt)
    for j in np.argsort(-ltr_score):
        j = int(j)
        if j not in seen:
            sel.append(j)
            seen.add(j)
    return [int(cids[j]) for j in sel]


def _order_cids_for_gdn(ranked_cids, cids_arr, aux, mode=GDN_ORDER_MODE, k=5):
    top = list(ranked_cids[:k])
    if len(top) <= 1 or mode == "descending":
        return top
    if mode == "ascending":
        return list(reversed(top))
    if mode == "hop_tail_adjacent":
        if not aux.get("pass2_active", False):
            return list(reversed(top))
        cid_to_idx = {int(c): idx for idx, c in enumerate(cids_arr)}
        p1_rb = aux["p1_rb"]
        p2_rb = aux["p2_rb"]
        c_h1 = max(top, key=lambda c: float(p1_rb[cid_to_idx[c]]) if c in cid_to_idx else -99.0)
        rem_h2 = [c for c in top if c != c_h1]
        c_h2 = max(rem_h2, key=lambda c: float(p2_rb[cid_to_idx[c]]) if c in cid_to_idx else -99.0)
        others = [c for c in top if c != c_h1 and c != c_h2]
        return list(reversed(others)) + [c_h1, c_h2]
    raise ValueError(f"Unknown GDN order mode: {mode}")


def run_phase5_retrieval_pipeline(questions):
    t_pipe = time.time()
    n_q = len(questions)
    from huggingface_hub import hf_hub_download
    import lightgbm  # noqa: F401 - ensure LightGBM available for unpickling phase3_ltr_bundle.pkl

    ltr_path = PHASE3_LTR_BUNDLE_PATH or hf_hub_download(
        repo_id=Q2_MODEL_PATH,
        revision=Q2_MODEL_REVISION,
        filename="phase3_ltr_bundle.pkl",
        token=HF_READ_TOKEN,
    )
    with open(ltr_path, "rb") as pf:
        ltr_bundle = pickle.load(pf)
    slot_cfg = ltr_bundle.get("slot_config", {"h1_slots": 3, "h2_slots": 3, "max_per_title": 0, "ruri_weight": 0.75})
    ruri_weight = float(slot_cfg.get("ruri_weight", 0.75))

    # 1. Pass 1: BM25 + Precomputed Dense + Weighted RRF + Fine-tuned Ruri/BGE Reranker
    pass1_rrf, pass1_rank_maps = {}, {}
    p1_cids_all = set()
    active_p1_retrievers = [r for r in RETRIEVERS if r in W_RRF]
    for it in questions:
        qid, q = it["q_id"], it["question"]
        per_r = {}
        rank_map = {}
        if "bm25" in RETRIEVERS and bm25 is not None:
            per_r["bm25"] = bm25.search(q, k=RETRIEVER_TOP_K["bm25"])
        for dname in DENSE_NAMES:
            per_r[dname] = DENSE_RESULTS[dname].get(q, [])
        for rname, lst in per_r.items():
            rank_map[rname] = {int(cid): rk for rk, (cid, _) in enumerate(lst, 1)}
        pass1_rank_maps[qid] = rank_map
        fused = _weighted_rrf(per_r, {r: W_RRF.get(r, 1.0) for r in per_r}, k=RRF_K)
        pass1_rrf[qid] = fused
        for cid, _ in fused[:RERANK_CANDIDATES]:
            p1_cids_all.add(cid)

    chunk_map = {int(c["chunk_id"]): c for c in get_chunks(sorted(p1_cids_all))}

    pass1_rerank = {"ruri": {}, "bge": {}}
    for rname in ("ruri", "bge"):
        t_rr = time.time()
        rr = Reranker(RERANKER_CONFIGS[rname])
        for it in questions:
            qid, q = it["q_id"], it["question"]
            cids = [c for c, _ in pass1_rrf[qid][:RERANK_CANDIDATES]]
            passages = [chunk_map[c]["title"] + "\\n" + chunk_map[c]["text"] for c in cids]
            scores = rr.score(q, passages)
            pass1_rerank[rname][qid] = dict(zip(cids, scores))
        del rr
        free_gpu()
        print(f"[phase6-p1-rerank:{rname}] {n_q}問完了 ({time.time() - t_rr:.1f}s)")

    s1_by_qid = {}
    q2_prompts = []
    for it in questions:
        qid = it["q_id"]
        rz = _z_map(pass1_rerank["ruri"][qid])
        bz = _z_map(pass1_rerank["bge"][qid])
        s1_by_qid[qid] = {c: 0.55 * rz.get(c, 0.0) + 0.45 * bz.get(c, 0.0) for c in rz}
        ranked_p1 = sorted(s1_by_qid[qid].keys(), key=lambda c: (-s1_by_qid[qid][c], c))
        top4 = _pick_p1_top4_for_q2(ranked_p1, chunk_map, title_cap=P1_PROMPT_TITLE_CAP)
        q2_prompts.append(_format_q2_prompt(it["question"], [chunk_map[c] for c in top4]))

    # 2. Q2 GRPO Generation
    t_q2 = time.time()
    q2_list = _generate_q2_queries(Q2_MODEL_PATH, q2_prompts, batch_size=16, max_new_tokens=48)
    q2_by_qid = {}
    active_items = []
    for it, q2_str in zip(questions, q2_list):
        q2_by_qid[it["q_id"]] = q2_str
        if q2_str != "NONE":
            active_items.append(it)
    print(f"[phase6-q2] active Pass-2: {len(active_items)}/{n_q} ({time.time() - t_q2:.1f}s)")

    # 3. Pass 2 Retrieval & Rerank (BM25 + Ruri + BGE, only on active_items)
    unique_q2 = list(dict.fromkeys(q2_by_qid[it["q_id"]] for it in active_items))
    pass2_ret = {"bm25": {}, "ruri": {}, "bge": {}}
    if unique_q2:
        if "bm25" in RETRIEVERS and bm25 is not None:
            for q2 in unique_q2:
                pass2_ret["bm25"][q2] = bm25.search(q2, k=PASS2_TOP_K)
        for dname in ("ruri", "bge"):
            if dname in DENSE_INDEXES:
                res_map = search_dense_index(dname, unique_q2)
                pass2_ret[dname] = {q2: lst[:PASS2_TOP_K] for q2, lst in res_map.items()}

    p2_rrf_weights = {"bm25": 2.2, "bge": 1.3, "ruri": 1.0}
    pass2_rrf, pass2_cands_by_qid, pass2_rank_maps = {}, {}, {}
    extra_cids = set()
    for it in active_items:
        qid = it["q_id"]
        q2 = q2_by_qid[qid]
        per_r = {r: pass2_ret[r].get(q2, []) for r in pass2_ret if pass2_ret[r]}
        pass2_rank_maps[qid] = {r: {int(cid): rk for rk, (cid, _) in enumerate(lst, 1)} for r, lst in per_r.items()}
        fused = _weighted_rrf(per_r, p2_rrf_weights, k=RRF_K)
        pass2_rrf[qid] = fused
        cands = [c for c, _ in fused[:PASS2_RERANK_CANDIDATES]]
        pass2_cands_by_qid[qid] = cands
        for c in cands:
            if c not in chunk_map:
                extra_cids.add(c)
    if extra_cids:
        for cobj in get_chunks(sorted(extra_cids)):
            chunk_map[int(cobj["chunk_id"])] = cobj

    pass2_rerank = {"ruri": {}, "bge": {}}
    if active_items:
        for rname in ("ruri", "bge"):
            t_rr2 = time.time()
            rr = Reranker(RERANKER_CONFIGS[rname])
            for it in active_items:
                qid = it["q_id"]
                q2 = q2_by_qid[qid]
                cids = pass2_cands_by_qid[qid]
                passages = [chunk_map[c]["title"] + "\\n" + chunk_map[c]["text"] for c in cids]
                scores = rr.score(q2, passages)
                pass2_rerank[rname][qid] = dict(zip(cids, scores)) if cids else {}
            del rr
            free_gpu()
            print(f"[phase6-p2-rerank:{rname}] {len(active_items)}問完了 ({time.time() - t_rr2:.1f}s)")

    # 4. 42-Feature Extraction + Dual-LTR Scoring + Conditional Slot + slot_k5_hop_tail Ordering
    generation_inputs = []
    for it in questions:
        qid, q1 = it["q_id"], it["question"]
        q2_str = q2_by_qid[qid]
        is_active = int(q2_str != "NONE")
        cand_cids = list(dict.fromkeys(
            [c for c, _ in pass1_rrf[qid][:RERANK_CANDIDATES]] + pass2_cands_by_qid.get(qid, [])
        ))
        if not cand_cids:
            generation_inputs.append({"q_id": qid, "question": q1, "contexts": []})
            continue

        q_toks = _safe_tok_set(q1)
        q2_toks = _safe_tok_set(q2_str) if is_active else set()
        p1_rrf_d = dict(pass1_rrf[qid])
        p2_rrf_d = dict(pass2_rrf.get(qid, []))
        p1_rraw_d = pass1_rerank["ruri"][qid]
        p1_braw_d = pass1_rerank["bge"][qid]
        p2_rraw_d = pass2_rerank["ruri"].get(qid, {})
        p2_braw_d = pass2_rerank["bge"].get(qid, {})
        p1_rz, p1_bz = _z_map(p1_rraw_d), _z_map(p1_braw_d)
        p2_rz, p2_bz = _z_map(p2_rraw_d), _z_map(p2_braw_d)

        p1_ranked = sorted(s1_by_qid[qid].keys(), key=lambda c: (-s1_by_qid[qid][c], c))
        p1_top1_toks = set()
        if p1_ranked:
            c1 = chunk_map.get(p1_ranked[0], {})
            p1_top1_toks = _safe_tok_set((c1.get("title") or "") + " " + (c1.get("text") or ""))
        p1_top2_pairs = [
            ((chunk_map.get(c, {}).get("title") or ""), (chunk_map.get(c, {}).get("text") or ""))
            for c in p1_ranked[:2]
        ]

        title_counts = Counter()
        title_to_gid = {}
        cands_by_title = defaultdict(list)
        for cid in cand_cids:
            t = (chunk_map.get(cid, {}).get("title") or "")
            if t:
                title_counts[t] += 1
                if t not in title_to_gid:
                    title_to_gid[t] = len(title_to_gid)
            s_comb = 0.55 * float(p1_rz.get(cid, -3.0)) + 0.45 * float(p1_bz.get(cid, -3.0))
            if is_active and cid in p2_rz:
                s_comb = max(s_comb, 0.55 * float(p2_rz.get(cid, -3.0)) + 0.45 * float(p2_bz.get(cid, -3.0)))
            cands_by_title[t].append((s_comb, cid))

        within_title_rank_map = {}
        for t, lst in cands_by_title.items():
            if not t:
                for _, cid in lst:
                    within_title_rank_map[cid] = 0
            else:
                for r_idx, (_, cid) in enumerate(sorted(lst, key=lambda x: (-x[0], x[1]))):
                    within_title_rank_map[cid] = r_idx

        empty_title_seq = -1
        rows = []
        for cid in cand_cids:
            cobj = chunk_map.get(cid, {})
            title = (cobj.get("title") or "")
            text = (cobj.get("text") or "")
            c_toks = _safe_tok_set(title + " " + text)
            if title:
                t_gid, t_cnt = title_to_gid[title], title_counts[title]
            else:
                t_gid, t_cnt = empty_title_seq, 1
                empty_title_seq -= 1
            t_in_p1_top2 = int(
                bool(len(title) >= 2 and any(title != p1_t and title in p1_txt for p1_t, p1_txt in p1_top2_pairs))
            )
            ent_jacc = (
                len(c_toks & p1_top1_toks) / max(1, len(c_toks | p1_top1_toks))
                if p1_top1_toks else 0.0
            )
            rows.append({
                "chunk_id": cid,
                "title_group_id": t_gid,
                "pass2_active": is_active,
                "p1_rrf": p1_rrf_d.get(cid, 0.0),
                "p2_rrf": p2_rrf_d.get(cid, 0.0),
                "p1_hit_count": sum(1 for r in active_p1_retrievers if cid in pass1_rank_maps[qid].get(r, {})),
                "p2_hit_count": sum(1 for r in pass2_rank_maps.get(qid, {}) if cid in pass2_rank_maps[qid][r]),
                "p1_rerank_ruri_raw": float(p1_rraw_d.get(cid, -99.0)),
                "p1_rerank_bge_raw": float(p1_braw_d.get(cid, -99.0)),
                "p2_rerank_ruri_raw": float(p2_rraw_d.get(cid, -99.0)),
                "p2_rerank_bge_raw": float(p2_braw_d.get(cid, -99.0)),
                "p1_rerank_ruri_z": float(p1_rz.get(cid, -3.0)),
                "p1_rerank_bge_z": float(p1_bz.get(cid, -3.0)),
                "p2_rerank_ruri_z": float(p2_rz.get(cid, -3.0)),
                "p2_rerank_bge_z": float(p2_bz.get(cid, -3.0)),
                "within_title_rank": within_title_rank_map[cid],
                "same_title_count": t_cnt,
                "q1_tok_overlap": len(q_toks & c_toks) / max(1, len(q_toks)),
                "q2_tok_overlap": (len(q2_toks & c_toks) / max(1, len(q2_toks))) if q2_toks else 0.0,
                "title_in_q1": int(bool(title and title in q1)),
                "title_in_q2": int(bool(is_active and title and title in q2_str)),
                "title_in_p1_top2_text": t_in_p1_top2,
                "entity_jaccard_p1_top1": ent_jacc,
                "text_len": len(text),
            })

        cids_arr, X_q, aux = _build_42_features_for_query(rows, ruri_weight=ruri_weight)
        s_ltr = _score_ltr_bundle(ltr_bundle, X_q)
        ranked_cids = _conditional_slot_rank(
            cids_arr, s_ltr, aux,
            h1_slots=slot_cfg.get("h1_slots", 3),
            h2_slots=slot_cfg.get("h2_slots", 3),
            max_per_title=slot_cfg.get("max_per_title", 0),
            adaptive_p2_thresh=slot_cfg.get("adaptive_p2_thresh", None),
        )
        k_use = CONTEXT_TOP_K if is_active else PASS1_ONLY_TOP_K
        ordered_cids = _order_cids_for_gdn(ranked_cids, cids_arr, aux, mode=GDN_ORDER_MODE, k=k_use)
        ctxs = [chunk_map[c] for c in ordered_cids if c in chunk_map]
        generation_inputs.append({"q_id": qid, "question": q1, "contexts": ctxs})

    gc.collect()
    free_gpu()
    print(f"[phase6-pipeline] 全{n_q}問の検索・Q2・42特徴Dual-LTR完了 ({time.time() - t_pipe:.1f}s)")
    return generation_inputs
'''


def _src_to_lines(code: str) -> List[str]:
    lines = code.splitlines(keepends=True)
    if lines and lines[-1].endswith("\n"):
        lines[-1] = lines[-1][:-1]
    return lines


def _replace_python_assignment(lines: List[str], var_name: str, new_value_repr: str) -> bool:
    prefix = f"{var_name} ="
    for idx, line in enumerate(lines):
        if line.lstrip().startswith(prefix):
            indent = line[: len(line) - len(line.lstrip())]
            trailing = "\n" if line.endswith("\n") else ""
            lines[idx] = f"{indent}{var_name} = {new_value_repr}{trailing}"
            return True
    return False


def _replace_ruri_reranker_in_step1(lines: List[str], reranker_repo: str, reranker_rev: str) -> bool:
    in_reranker_cfg = False
    in_ruri = False
    replaced_model = False
    replaced_rev = False
    for idx, line in enumerate(lines):
        if "RERANKER_CONFIGS" in line and "=" in line:
            in_reranker_cfg = True
            continue
        if not in_reranker_cfg:
            continue
        if not in_ruri and '"ruri": {' in line:
            in_ruri = True
            continue
        if in_ruri and line.strip().startswith("},"):
            break
        if in_ruri and '"model":' in line:
            trailing = "\n" if line.endswith("\n") else ""
            lines[idx] = f'        "model": {json.dumps(reranker_repo)},{trailing}'
            replaced_model = True
        elif in_ruri and '"revision":' in line:
            trailing = "\n" if line.endswith("\n") else ""
            lines[idx] = f'        "revision": {json.dumps(reranker_rev)},{trailing}'
            replaced_rev = True
    return replaced_model and replaced_rev


def patch_notebook_for_phase6(
    nb_in_path: str,
    nb_out_path: str,
    *,
    reranker_repo: str,
    reranker_rev: str,
    q2_repo: str,
    q2_rev: str,
    answerer_repo: str,
    answerer_rev: str,
) -> None:
    with open(nb_in_path, encoding="utf-8") as f:
        nb = json.load(f)

    locked_sources: Dict[str, str] = {}
    found_steps = set()

    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src_list = cell.get("source", [])
        src_str = "".join(src_list)

        if "# [step7.2 generator]" in src_str:
            locked_sources["step7.2"] = src_str
        elif "# [step8.1 generation]" in src_str:
            locked_sources["step8.1"] = src_str
        elif "# [step1.1 config]" in src_str:
            found_steps.add("step1.1")
            lines = list(src_list)
            if not _replace_ruri_reranker_in_step1(lines, reranker_repo, reranker_rev):
                raise RuntimeError("Failed to patch RERANKER_CONFIGS['ruri'] in [step1.1 config]")
            for k, val in (
                ("RUN_ID", '"phase6_hf_final"'),
                ("CONTEXT_TOP_K", "5"),
                ("PASS1_ONLY_TOP_K", "5"),
                ("Q2_MODEL_PATH", json.dumps(q2_repo)),
                ("Q2_MODEL_REVISION", json.dumps(q2_rev)),
                ("READER_MODEL_PATH", json.dumps(answerer_repo)),
                ("READER_MODEL_REVISION", json.dumps(answerer_rev)),
            ):
                if not _replace_python_assignment(lines, k, val):
                    raise RuntimeError(f"Failed to patch {k} in [step1.1 config]")
            cell["source"] = lines
            cell["outputs"] = []
            cell["execution_count"] = None
        elif "# [step5.1 pipeline]" in src_str:
            found_steps.add("step5.1")
            cell["source"] = _src_to_lines(PHASE6_STEP5_PIPELINE_SOURCE)
            cell["outputs"] = []
            cell["execution_count"] = None
        elif "# [step6.1 retrieval]" in src_str:
            found_steps.add("step6.1")
            updated = src_str.replace(
                '"reranker": ["ruri", "bge"]',
                '"reranker": ["ruri (phase6-p2)", "bge"]',
            ).replace(
                "weighted_rrf+phase2b_q2+phase3_ltr_slot33",
                "weighted_rrf+phase6_p3_q2_grpo+dual_ltr42_slot_nocap_k5_hop_tail",
            )
            cell["source"] = _src_to_lines(updated)
            cell["outputs"] = []
            cell["execution_count"] = None
        elif "# [step7.1 generation-config]" in src_str:
            found_steps.add("step7.1")
            cell["outputs"] = []
            cell["execution_count"] = None

    missing_steps = {"step1.1", "step5.1", "step6.1", "step7.1"} - found_steps
    if missing_steps:
        raise RuntimeError(f"Missing expected cells in {nb_in_path}: {sorted(missing_steps)}")
    if "step7.2" not in locked_sources or "step8.1" not in locked_sources:
        raise RuntimeError("Competition-locked cells [step7.2 generator] / [step8.1 generation] missing!")

    # Clear stale outputs on locked cells without mutating a single character of source
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        s = "".join(cell.get("source", []))
        if "# [step7.2 generator]" in s:
            assert s == locked_sources["step7.2"]
            cell["outputs"] = []
            cell["execution_count"] = None
        elif "# [step8.1 generation]" in s:
            assert s == locked_sources["step8.1"]
            cell["outputs"] = []
            cell["execution_count"] = None

    os.makedirs(os.path.dirname(os.path.abspath(nb_out_path)), exist_ok=True)
    with open(nb_out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
        f.write("\n")


def run_runtime_smoke_checks(
    p2_stage: str,
    q2_stage: str,
    ans_stage: str,
    verify_vllm: bool = False,
) -> None:
    import gc
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. P2 Ruri Reranker
    tok_p2 = AutoTokenizer.from_pretrained(p2_stage)
    mdl_p2 = AutoModelForSequenceClassification.from_pretrained(p2_stage, dtype=dtype).to(device).eval()
    enc = tok_p2(["日本の首都はどこですか"], ["東京都は日本の首都です。"], return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.inference_mode():
        out_logits = mdl_p2(**enc).logits.float()
    p2_dtype_used = str(dtype)
    if not torch.isfinite(out_logits).all() and device != "cpu":
        mdl_p2.float()
        with torch.inference_mode():
            out_logits = mdl_p2(**enc).logits.float()
        p2_dtype_used = "torch.float32 (fp16 fallback)"
    assert torch.isfinite(out_logits).all(), "Non-finite logits from staged P2 reranker!"
    print(f"[Check:P2-Reranker] OK shape={tuple(out_logits.shape)} dtype={p2_dtype_used}", flush=True)
    del mdl_p2, tok_p2, enc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. P3 Q2 Generator
    tok_q2 = AutoTokenizer.from_pretrained(q2_stage)
    mdl_q2 = AutoModelForCausalLM.from_pretrained(q2_stage, dtype=dtype).to(device).eval()
    msg_q2 = [{"role": "user", "content": "テスト質問：日本の首都は？\n[1] 東京\n日本の首都である。"}]
    p_q2 = tok_q2.apply_chat_template(msg_q2, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc_q2 = tok_q2([p_q2], return_tensors="pt").to(device)
    pad_id = tok_q2.pad_token_id if tok_q2.pad_token_id is not None else tok_q2.eos_token_id
    with torch.inference_mode():
        gen_q2 = mdl_q2.generate(**enc_q2, max_new_tokens=16, do_sample=False, pad_token_id=pad_id)
    assert gen_q2.shape[1] >= enc_q2["input_ids"].shape[1]
    print(f"[Check:P3-Q2] OK generated_len={gen_q2.shape[1] - enc_q2['input_ids'].shape[1]}", flush=True)
    del mdl_q2, tok_q2, enc_q2, gen_q2
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. P1 Answerer Config (+ optional vLLM check)
    ans_cfg = AutoConfig.from_pretrained(ans_stage)
    assert ans_cfg.architectures == ["Qwen3_5ForConditionalGeneration"], ans_cfg.architectures
    assert getattr(ans_cfg, "model_type", None) == "qwen3_5", getattr(ans_cfg, "model_type", None)
    print(f"[Check:P1-Config] OK arch={ans_cfg.architectures} model_type={ans_cfg.model_type}", flush=True)

    if verify_vllm:
        from vllm import LLM, SamplingParams
        llm = LLM(
            model=ans_stage,
            dtype="float16",
            max_model_len=2048,
            gpu_memory_utilization=0.45,
            enforce_eager=True,
            limit_mm_per_prompt={"image": 0, "video": 0},
        )
        outs = llm.generate(["テスト"], SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
        assert len(outs) == 1
        print("[Check:P1-vLLM] OK with limit_mm_per_prompt={'image':0,'video':0}", flush=True)
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_self_test() -> None:
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    with tempfile.TemporaryDirectory() as tmpd:
        # 1. Mock safetensors + causal config -> test ConditionalGeneration config repair
        p1_src = os.path.join(tmpd, "p1_src")
        p3_src = os.path.join(tmpd, "p3_src")
        p2_src = os.path.join(tmpd, "p2_src")
        for d in (p1_src, p3_src, p2_src):
            os.makedirs(d, exist_ok=True)

        fake_hdr = {
            f"{QWEN_LM_PREFIX}layers.{i}.weight": {"dtype": "BF16", "shape": [2], "data_offsets": [i * 4, i * 4 + 4]}
            for i in range(10)
        }
        hdr_bytes = json.dumps(fake_hdr).encode("utf-8")
        sf_payload = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + (b"\x00" * 40)
        for d in (p1_src, p3_src, p2_src):
            with open(os.path.join(d, "model.safetensors"), "wb") as f:
                f.write(sf_payload)
            with open(os.path.join(d, "tokenizer_config.json"), "w", encoding="utf-8") as f:
                json.dump({"is_local": True}, f)

        with open(os.path.join(p1_src, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text", "vocab_size": 248320, "hidden_size": 1024}, f)
        with open(os.path.join(p3_src, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text", "vocab_size": 248320}, f)
        with open(os.path.join(p2_src, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"architectures": ["ModernBertForSequenceClassification"], "model_type": "modernbert"}, f)

        base_cond = {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "image_token_id": 248056,
            "video_token_id": 248057,
            "text_config": {"vocab_size": 248320, "hidden_size": 1024, "tie_word_embeddings": True},
            "vision_config": {"depth": 12},
        }

        X_mock = np.random.RandomState(0).randn(20, 42)
        y_mock = np.array([0, 1] * 10)
        scaler = StandardScaler().fit(X_mock)
        lr = LogisticRegression().fit(scaler.transform(X_mock), y_mock)
        ltr_path = os.path.join(tmpd, "phase3_ltr_bundle.pkl")
        with open(ltr_path, "wb") as f:
            pickle.dump({
                "scaler": scaler, "lr_supp": lr, "lr_prim": lr, "gb_supp": lr, "gb_prim": lr,
                "lgb_ranker": None,
                "ensemble_weights": {"lr": 0.4, "gb": 0.2, "lgb_ranker": 0.4},
                "slot_config": {"h1_slots": 3, "h2_slots": 3, "max_per_title": 0, "ruri_weight": 0.75},
            }, f)

        st_root = os.path.join(tmpd, "stage")
        p2_meta = stage_p2_reranker(p2_src, os.path.join(st_root, "p2"), DEFAULT_RERANKER_REPO)
        p3_meta = stage_p3_q2_generator(p3_src, ltr_path, os.path.join(st_root, "p3"), DEFAULT_Q2_REPO)
        p1_meta = stage_p1_answerer(p1_src, os.path.join(st_root, "p1"), DEFAULT_ANSWERER_REPO, base_cond)
        assert p2_meta["architectures"] == ["ModernBertForSequenceClassification"]
        assert p3_meta["n_features"] == 42 and abs(p3_meta["ruri_weight"] - 0.75) < 1e-6
        assert p1_meta["architectures"] == ["Qwen3_5ForConditionalGeneration"]

        # 2. Syntax-check PHASE6_STEP5_PIPELINE_SOURCE + verify step1/5/6 patching preserves EMBED_CONFIGS & locked cells
        compile(PHASE6_STEP5_PIPELINE_SOURCE, "<phase6_step5_1>", "exec")
        nb_in = os.path.join(tmpd, "in.ipynb")
        nb_out = os.path.join(tmpd, "out.ipynb")
        locked_72 = "# [step7.2 generator]\nprint('LOCKED_72')\n"
        locked_81 = "# [step8.1 generation]\nprint('LOCKED_81')\n"
        mock_nb = {
            "cells": [
                {"cell_type": "code", "source": _src_to_lines(
                    '# [step1.1 config]\nRUN_ID = "old"\nEMBED_CONFIGS = {\n    "ruri": {\n        "model": "cl-nagoya/ruri-v3-310m",\n        "revision": "emb_rev_keep",\n    },\n}\nRERANKER_CONFIGS = {\n    "ruri": {\n        "model": "cl-nagoya/ruri-v3-reranker-310m",\n        "revision": "oldrev",\n    },\n}\nCONTEXT_TOP_K = 7\nPASS1_ONLY_TOP_K = 5\nQ2_MODEL_PATH = "a"\nQ2_MODEL_REVISION = "b"\nREADER_MODEL_PATH = "c"\nREADER_MODEL_REVISION = "d"\n'
                )},
                {"cell_type": "code", "source": _src_to_lines("# [step5.1 pipeline]\nprint('old51')\n")},
                {"cell_type": "code", "source": _src_to_lines('# [step6.1 retrieval]\ncfg = {"reranker": ["ruri", "bge"], "fusion": "weighted_rrf+phase2b_q2+phase3_ltr_slot33"}\n')},
                {"cell_type": "code", "source": _src_to_lines("# [step7.1 generation-config]\n")},
                {"cell_type": "code", "source": _src_to_lines(locked_72)},
                {"cell_type": "code", "source": _src_to_lines(locked_81)},
            ],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        with open(nb_in, "w", encoding="utf-8") as f:
            json.dump(mock_nb, f)

        patch_notebook_for_phase6(
            nb_in, nb_out,
            reranker_repo=DEFAULT_RERANKER_REPO, reranker_rev="rev_p2",
            q2_repo=DEFAULT_Q2_REPO, q2_rev="rev_q2",
            answerer_repo=DEFAULT_ANSWERER_REPO, answerer_rev="rev_p1",
        )
        with open(nb_out, encoding="utf-8") as f:
            patched = json.load(f)
        s0 = "".join(patched["cells"][0]["source"])
        assert '"cl-nagoya/ruri-v3-310m"' in s0 and '"emb_rev_keep"' in s0
        assert 'CONTEXT_TOP_K = 5' in s0 and '"rev_p2"' in s0 and 'Q2_MODEL_REVISION = "rev_q2"' in s0
        assert 'READER_MODEL_REVISION = "rev_p1"' in s0
        assert "hop_tail_adjacent" in "".join(patched["cells"][1]["source"])
        assert "".join(patched["cells"][4]["source"]) == locked_72.rstrip("\n")
        assert "".join(patched["cells"][5]["source"]) == locked_81.rstrip("\n")
    print("UPLOAD_PHASE6_HF_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload Phase 6 Models to HF & Build Phase 6 T4 Notebook")
    parser.add_argument("--reranker_dir", default="", help="Path to best_ruri_reranker")
    parser.add_argument("--q2_dir", default="", help="Path to merged_p3_q2_grpo_model (or soup_q2_grpo_07_sft_03)")
    parser.add_argument("--ltr_bundle", default="", help="Path to phase3_ltr_bundle.pkl")
    parser.add_argument("--answerer_dir", default="", help="Path to merged_p1_grpo_model")
    parser.add_argument("--reranker_repo", default=DEFAULT_RERANKER_REPO)
    parser.add_argument("--q2_repo", default=DEFAULT_Q2_REPO)
    parser.add_argument("--answerer_repo", default=DEFAULT_ANSWERER_REPO)
    parser.add_argument("--staging_dir", default="/tmp/phase6_hf_staging")
    parser.add_argument("--notebook_in", default="", help="Path to rag_baseline_phase5_hf.ipynb")
    parser.add_argument("--notebook_out", default="", help="Output path for rag_baseline_phase6_hf.ipynb")
    parser.add_argument("--base_config", default="", help="Optional local base Qwen/Qwen3.5-0.8B config.json")
    parser.add_argument("--hf_token", default="")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--dry_run", action="store_true", help="Stage, repair, and validate locally without HF upload")
    parser.add_argument("--skip_load_check", action="store_true", help="Skip PyTorch forward smoke test")
    parser.add_argument("--verify_vllm", action="store_true", help="Run vLLM load check with limit_mm_per_prompt on staged Answerer")
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    reranker_dir = resolve_first_existing(
        [
            args.reranker_dir,
            "p2_reranker_model/best_ruri_reranker",
            "/content/p2_reranker_model/best_ruri_reranker",
            "/content/drive/MyDrive/llm2026-final/Google Colab/Phase4_train_p3_q2_grpo/p2_reranker_model/best_ruri_reranker",
            "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase2_Retrieval_LTR/Phase2a_train_p2_reranker/p2_reranker_model/best_ruri_reranker",
        ],
        "P2 Reranker dir",
    )
    q2_dir = resolve_first_existing(
        [
            args.q2_dir,
            "p3_q2_grpo_model/merged_p3_q2_grpo_model",
            "/content/p3_q2_grpo_model/merged_p3_q2_grpo_model",
            "/content/drive/MyDrive/llm2026-final/Google Colab/Phase4_train_p3_q2_grpo/p3_q2_grpo_model/merged_p3_q2_grpo_model",
        ],
        "P3 Q2 Generator dir",
    )
    ltr_bundle = resolve_first_existing(
        [
            args.ltr_bundle,
            "p3_e2e_results/dual_ltr_grpo_10/phase3_ltr_bundle.pkl",
            "/content/p3_e2e_results/dual_ltr_grpo_10/phase3_ltr_bundle.pkl",
            "/content/drive/MyDrive/llm2026-final/Google Colab/Phase4_train_p3_q2_grpo/p3_e2e_results/dual_ltr_grpo_10/phase3_ltr_bundle.pkl",
        ],
        "Phase 3 Dual-LTR bundle",
        expect_dir=False,
    )
    answerer_dir = resolve_first_existing(
        [
            args.answerer_dir,
            "p1_answerer_grpo_model/merged_p1_grpo_model",
            "/content/p1_answerer_grpo_model/merged_p1_grpo_model",
            "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase3_train_answerer_model/Phase3c_train_p1_answerer_grpo/p1_answerer_grpo_model/merged_p1_grpo_model",
        ],
        "P1 Answerer dir",
    )
    nb_in = resolve_first_existing(
        [
            args.notebook_in,
            "rag_baseline_phase5_hf.ipynb",
            "/content/rag_baseline_phase5_hf.ipynb",
            "/content/drive/MyDrive/llm2026-final/antigravity20261118/0_handoff/notebooks/rag_baseline_phase5_hf.ipynb",
        ],
        "rag_baseline_phase5_hf.ipynb",
        expect_dir=False,
    )
    nb_out = args.notebook_out or os.path.join(os.path.dirname(os.path.abspath(nb_in)), "rag_baseline_phase6_hf.ipynb")

    base_cond_cfg = fetch_base_qwen_config(args.base_config or None)

    p2_stage = os.path.join(args.staging_dir, "p2_reranker")
    q2_stage = os.path.join(args.staging_dir, "p3_q2_generator")
    ans_stage = os.path.join(args.staging_dir, "p1_answerer")

    p2_meta = stage_p2_reranker(reranker_dir, p2_stage, args.reranker_repo)
    q2_meta = stage_p3_q2_generator(q2_dir, ltr_bundle, q2_stage, args.q2_repo)
    ans_meta = stage_p1_answerer(answerer_dir, ans_stage, args.answerer_repo, base_cond_cfg)

    print(f"[Staged P2]  {p2_meta} -> {p2_stage}", flush=True)
    print(f"[Staged Q2]  {q2_meta} -> {q2_stage}", flush=True)
    print(f"[Staged P1]  {ans_meta} -> {ans_stage}", flush=True)

    if not args.skip_load_check:
        run_runtime_smoke_checks(p2_stage, q2_stage, ans_stage, verify_vllm=args.verify_vllm)

    if args.dry_run:
        dry_nb_out = args.notebook_out or os.path.join(args.staging_dir, "rag_baseline_phase6_hf.dry_run.ipynb")
        patch_notebook_for_phase6(
            nb_in, dry_nb_out,
            reranker_repo=args.reranker_repo, reranker_rev="DRY_RUN_P2_REV",
            q2_repo=args.q2_repo, q2_rev="DRY_RUN_Q2_REV",
            answerer_repo=args.answerer_repo, answerer_rev="DRY_RUN_P1_REV",
        )
        print(f"[DryRun] Staged & patched preview notebook -> {dry_nb_out}", flush=True)
        return

    from huggingface_hub import HfApi
    token = get_hf_token(args.hf_token, required=True)
    api = HfApi(token=token)

    rev_p2 = upload_folder_to_hf(
        api, p2_stage, args.reranker_repo, "Phase 6-P2: upload InfoNCE+MarginMSE fine-tuned Ruri reranker", args.private
    )
    rev_q2 = upload_folder_to_hf(
        api, q2_stage, args.q2_repo, "Phase 6-P3: upload GRPO Q2 generator (grpo_10) + 42-feat Dual-LTR bundle", args.private
    )
    rev_p1 = upload_folder_to_hf(
        api, ans_stage, args.answerer_repo, "Phase 6-P1: upload GRPO Answerer with native Qwen3_5ForConditionalGeneration config", args.private
    )

    patch_notebook_for_phase6(
        nb_in, nb_out,
        reranker_repo=args.reranker_repo, reranker_rev=rev_p2,
        q2_repo=args.q2_repo, q2_rev=rev_q2,
        answerer_repo=args.answerer_repo, answerer_rev=rev_p1,
    )
    print("\n================ Phase 6 Production HF Upload Complete ================", flush=True)
    print(f"RERANKER : {args.reranker_repo} @ {rev_p2}", flush=True)
    print(f"Q2 + LTR : {args.q2_repo} @ {rev_q2}", flush=True)
    print(f"ANSWERER : {args.answerer_repo} @ {rev_p1}", flush=True)
    print(f"NOTEBOOK : {nb_out}", flush=True)


if __name__ == "__main__":
    main()
