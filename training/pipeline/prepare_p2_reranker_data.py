"""
prepare_p2_reranker_data.py
================================================================================
Phase 6-P2: `cl-nagoya/ruri-v3-reranker-310m` のマルチホップ適応学習用データを構築する。

設計仕様 (PHASE6_FINAL_IMPLEMENTATION_PLAN.md 準拠):
  1. `Qwen3-Reranker-0.6B` は完全に除外し、`Ruri-v3-reranker-310m` と
     `BAAI/bge-reranker-v2-m3` の 2 者のみで教師採点を行う。
  2. `rag_ltr_train_pool.jsonl` から Pass-1 ペア (Q1, C_hop1/C_hop2) に加え、
     Pass-2 サブクエリペア (Q2, C_hop2) も構築する。
  3. 2者教師スコア S_teacher = 0.55 * z(Ruri) + 0.45 * z(BGE) と、
     本文中の正解文字列 / 中間エンティティ (bridge_entity) 照合を組み合わせて
     偽陰性 (False Negative) を除外し、Hard Negatives を選別する。
  4. タイトル非重複で train / val に分割して JSONL 出力する。

※ Competition Rule 6.2 遵守のため、個別の質問文・正解・本文は表示しません。
================================================================================
"""

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


HF_REPO = "bumbuboon/llm-course-final-2026"
HF_REVISION = "main"

EMBED_CONFIGS = {
    "ruri": {
        "model": "cl-nagoya/ruri-v3-310m",
        "revision": "18b60fb8c2b9df296fb4212bb7d23ef94e579cd3",
        "query_prefix": "検索クエリ: ",
        "pooling": "mean",
        "normalize": True,
        "max_length": 8192,
        "trust_remote_code": False,
    },
    "bge": {
        "model": "BAAI/bge-m3",
        "revision": "5617a9f61b028005a4858fdac845db406aefb181",
        "query_prefix": "",
        "pooling": "cls",
        "normalize": True,
        "max_length": 8192,
        "trust_remote_code": False,
    },
}

EMB_INDICES = {
    "ruri": "ruri-v3-310m",
    "bge": "bge-m3",
}

RERANKER_CONFIGS = {
    "ruri": {
        "model": "cl-nagoya/ruri-v3-reranker-310m",
        "revision": "2c23c61a90583f0348880a2ffb2d7fd29e2d14f1",
        "max_length": 512,
        "batch_size": 128,
    },
    "bge": {
        "model": "BAAI/bge-reranker-v2-m3",
        "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        "max_length": 512,
        "batch_size": 128,
    },
}


def free_gpu() -> None:
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def pick_dtype(torch_mod: Any) -> Any:
    if not torch_mod.cuda.is_available():
        return torch_mod.float32
    major, _ = torch_mod.cuda.get_device_capability(0)
    return torch_mod.bfloat16 if major >= 8 else torch_mod.float16


def norm_for_match(text: Any) -> str:
    t = unicodedata.normalize("NFKC", str(text or "")).strip()
    t = re.sub(r"\s+", "", t)
    return t.strip("。、.,「」『』()（）")


_SUDACHI = None


def sudachi_tokenize(text: str) -> List[str]:
    global _SUDACHI
    from sudachipy import Dictionary, Tokenizer
    if _SUDACHI is None:
        _SUDACHI = Dictionary().create()
    return [
        m.dictionary_form()
        for m in _SUDACHI.tokenize(text, Tokenizer.SplitMode.C)
        if m.part_of_speech()[0] not in {"空白", "補助記号"}
    ]


class ChunkStore:
    def __init__(self, chunks_dir: str, index_root: str) -> None:
        self.chunks_dir = chunks_dir
        self.chunk_files = sorted(
            f for f in os.listdir(chunks_dir) if f.startswith("chunks-") and f.endswith(".jsonl")
        )
        self.offsets = np.load(os.path.join(index_root, "chunk_offsets.npy"))
        self.n_chunks = len(self.offsets)
        self._handles: Dict[str, Any] = {}

    def get_chunks(self, chunk_ids: Sequence[int]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for cid in chunk_ids:
            icid = int(cid)
            if icid < 0 or icid >= self.n_chunks:
                continue
            file_no, offset, length = self.offsets[icid]
            name = self.chunk_files[int(file_no)]
            if name not in self._handles:
                self._handles[name] = open(os.path.join(self.chunks_dir, name), "rb")
            fh = self._handles[name]
            fh.seek(int(offset))
            out.append(json.loads(fh.read(int(length))))
        return out

    def close(self) -> None:
        for fh in self._handles.values():
            fh.close()
        self._handles.clear()


class BM25Searcher:
    def __init__(self, path: str, k1: float = 1.2, b: float = 0.75) -> None:
        z = np.load(os.path.join(path, "bm25_tf.npz"))
        self.indptr, self.indices = z["indptr"], z["indices"]
        tf = z["data"].astype(np.float32)
        doclen = np.load(os.path.join(path, "bm25_doclen.npy")).astype(np.float32)
        with open(os.path.join(path, "bm25_vocab.txt"), encoding="utf-8") as f:
            self.vocab = {t: i for i, t in enumerate(f.read().split("\n")[:-1])}
        n = len(doclen)
        df = np.diff(self.indptr)
        idf = np.maximum(np.log((n - df + 0.5) / (df + 0.5)), 1e-6).astype(np.float32)
        norm = k1 * (1 - b + b * doclen / doclen.mean())
        term = np.repeat(np.arange(len(df), dtype=np.int32), df)
        self.weights = idf[term] * tf * (k1 + 1) / (tf + norm[self.indices])
        self._term = term
        self.n = n
        self.n_vocab = len(self.indptr) - 1

    def search(self, query: str, k: int = 80) -> List[Tuple[int, float]]:
        terms = {self.vocab[t] for t in sudachi_tokenize(query) if t in self.vocab}
        if not terms:
            return []
        scores = np.zeros(self.n, dtype=np.float32)
        for j in terms:
            s, e = self.indptr[j], self.indptr[j + 1]
            scores[self.indices[s:e]] += self.weights[s:e]
        k = min(k, int((scores > 0).sum()))
        if k == 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        return [(int(d), float(scores[d])) for d in sorted(top.tolist(), key=lambda d: (-scores[d], d))]

    def search_batch(
        self,
        queries: Sequence[str],
        k: int = 80,
        batch_size: int = 128,
    ) -> Dict[str, List[Tuple[int, float]]]:
        if not queries:
            return {}
        out: Dict[str, List[Tuple[int, float]]] = {}
        try:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA not available")

            t0 = time.time()
            try:
                import scipy.sparse as sp
                mat = sp.csr_matrix(
                    (self.weights, self.indices, self.indptr),
                    shape=(self.n_vocab, self.n),
                ).T.tocsr()
                csr_gpu = torch.sparse_csr_tensor(
                    torch.from_numpy(mat.indptr.astype(np.int32)).to("cuda"),
                    torch.from_numpy(mat.indices.astype(np.int32)).to("cuda"),
                    torch.from_numpy(mat.data.astype(np.float32)).to("cuda"),
                    size=(self.n, self.n_vocab),
                )
                del mat
            except ImportError:
                coo = torch.sparse_coo_tensor(
                    torch.stack([
                        torch.from_numpy(self.indices.astype(np.int64)),
                        torch.from_numpy(self._term.astype(np.int64)),
                    ]),
                    torch.from_numpy(self.weights),
                    size=(self.n, self.n_vocab),
                ).coalesce()
                csr_gpu = coo.to_sparse_csr().to("cuda")
                del coo

            print(f"  [BM25-GPU] Sparse CSR ({self.n:,} x {self.n_vocab:,}) loaded in {time.time() - t0:.1f}s", flush=True)
            top_k = min(k, self.n)
            total = len(queries)
            for start in range(0, total, batch_size):
                bq = queries[start:start + batch_size]
                q_mat = torch.zeros((self.n_vocab, len(bq)), dtype=torch.float32)
                has_terms = []
                for bi, q in enumerate(bq):
                    terms = {self.vocab[t] for t in sudachi_tokenize(q) if t in self.vocab}
                    has_terms.append(bool(terms))
                    if terms:
                        q_mat[list(terms), bi] = 1.0
                q_gpu = q_mat.to("cuda", non_blocking=True)
                scores = torch.sparse.mm(csr_gpu, q_gpu).T  # (B, N)
                vals, idxs = torch.topk(scores, k=top_k, dim=1)
                vals_cpu = vals.cpu().tolist()
                idxs_cpu = idxs.cpu().tolist()
                for bi, q in enumerate(bq):
                    if not has_terms[bi]:
                        out[q] = []
                    else:
                        out[q] = [
                            (int(d), float(v))
                            for d, v in zip(idxs_cpu[bi], vals_cpu[bi])
                            if v > 0.0
                        ]
                done = min(start + batch_size, total)
                if done % (batch_size * 40) == 0 or done == total:
                    print(f"  [BM25-GPU] {done:,}/{total:,} ({time.time() - t0:.1f}s)", flush=True)

            del csr_gpu, q_gpu, scores, vals, idxs
            free_gpu()
            return out
        except Exception as exc:
            print(f"  [BM25] GPU バッチ検索をスキップし CPU へフォールバック ({exc})", flush=True)
            t0 = time.time()
            for idx_q, q in enumerate(queries, 1):
                out[q] = self.search(q, k=k)
                if idx_q % 5000 == 0 or idx_q == len(queries):
                    print(f"  [BM25] {idx_q:,}/{len(queries):,} ({time.time() - t0:.1f}s)", flush=True)
            return out


class Encoder:
    def __init__(self, spec: Dict[str, Any]) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.spec = spec
        self.prefix = spec["query_prefix"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = pick_dtype(torch)
        kw = dict(revision=spec["revision"], trust_remote_code=spec["trust_remote_code"])
        self.tokenizer = AutoTokenizer.from_pretrained(spec["model"], **kw)
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModel.from_pretrained(spec["model"], dtype=dtype, attn_implementation="sdpa", **kw).to(self.device).eval()

    def encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        import torch
        import torch.nn.functional as F
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch = [self.prefix + t for t in texts[i:i + batch_size]]
                tok = self.tokenizer(
                    batch, padding=True, truncation=True, max_length=self.spec["max_length"], return_tensors="pt"
                ).to(self.device)
                hidden = self.model(**tok).last_hidden_state
                mask = tok["attention_mask"]
                pooling = self.spec["pooling"]
                if pooling == "mean":
                    m = mask.unsqueeze(-1).type_as(hidden)
                    vec = (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)
                elif pooling == "cls":
                    vec = hidden[:, 0]
                else:
                    raise ValueError(f"Unknown pooling: {pooling}")
                if self.spec["normalize"]:
                    vec = F.normalize(vec.float(), p=2, dim=1)
                out.append(vec.cpu().numpy())
        return np.vstack(out).astype(np.float32)


def search_dense_index(
    folder: str,
    spec: Dict[str, Any],
    queries: List[str],
    top_k: int = 80,
    embed_bs: int = 64,
    query_bs: int = 128,
    name: str = "",
) -> Dict[str, List[Tuple[int, float]]]:
    import torch
    tag = f"Dense:{name}" if name else "Dense"
    files = sorted(
        (int(m.group(1)), fname)
        for fname in os.listdir(folder)
        for m in [re.fullmatch(r"emb_(\d+)\.npy", fname)]
        if m
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    print(f"  [{tag}] Loading {spec['model']} & encoding {len(queries):,} unique queries...", flush=True)
    encoder = Encoder(spec)
    q_array = encoder.encode(queries, batch_size=embed_bs)
    del encoder
    free_gpu()

    q_gpu = torch.from_numpy(q_array).to(device)
    best_scores = torch.full((len(queries), top_k), -torch.inf, device=device)
    best_ids = torch.full((len(queries), top_k), -1, device=device, dtype=torch.long)
    offset = 0
    for shard_idx, (_, fname) in enumerate(files, 1):
        arr = np.load(os.path.join(folder, fname), allow_pickle=False)
        block = torch.from_numpy(arr).to(device, dtype=torch.float32)
        for start in range(0, len(queries), query_bs):
            stop = min(start + query_bs, len(queries))
            sim = q_gpu[start:stop] @ block.T
            vals, ids = torch.topk(sim, min(top_k, len(arr)), dim=1)
            ids += offset
            cand_s = torch.cat((best_scores[start:stop], vals), dim=1)
            cand_i = torch.cat((best_ids[start:stop], ids), dim=1)
            sel, order = torch.topk(cand_s, top_k, dim=1)
            best_scores[start:stop] = sel
            best_ids[start:stop] = cand_i.gather(1, order)
            del sim, vals, ids, cand_s, cand_i, sel, order
        offset += len(arr)
        del arr, block
        if shard_idx % max(1, len(files) // 5) == 0 or shard_idx == len(files):
            print(f"  [{tag}] Shard {shard_idx}/{len(files)} ({time.time() - t0:.1f}s)", flush=True)

    ids_list = best_ids.cpu().tolist()
    scores_list = best_scores.cpu().tolist()
    del q_gpu, best_scores, best_ids
    free_gpu()
    return {queries[i]: list(zip(ids_list[i], scores_list[i])) for i in range(len(queries))}


class TeacherReranker:
    def __init__(self, spec: Dict[str, Any]) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.spec = spec
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = pick_dtype(torch)
        self.fp32 = dtype == torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"])
        self.model = AutoModelForSequenceClassification.from_pretrained(
            spec["model"], revision=spec["revision"], dtype=dtype
        ).to(self.device).eval()

    def score_pairs_batch(
        self,
        queries: List[str],
        passages: List[str],
        batch_size: Optional[int] = None,
        log_interval: int = 100000,
        label: str = "Teacher",
    ) -> List[float]:
        import torch
        if not queries:
            return []
        bs = batch_size or self.spec["batch_size"]
        total = len(passages)
        order = sorted(range(total), key=lambda idx: len(passages[idx]) + len(queries[idx]))
        sorted_q = [queries[idx] for idx in order]
        sorted_p = [passages[idx] for idx in order]
        sorted_scores: List[float] = []
        t_start = time.time()
        next_log = log_interval if log_interval > 0 else total + 1

        with torch.inference_mode():
            for i in range(0, total, bs):
                bq = sorted_q[i:i + bs]
                bp = sorted_p[i:i + bs]
                tok = self.tokenizer(
                    bq, bp, padding=True, truncation=True, max_length=self.spec["max_length"], return_tensors="pt"
                ).to(self.device)
                logits = self.model(**tok).logits.float()
                if not torch.isfinite(logits).all() and not self.fp32:
                    self.model.float()
                    self.fp32 = True
                    return self.score_pairs_batch(
                        queries, passages, batch_size=bs, log_interval=log_interval, label=label
                    )
                col = logits[:, 0] if logits.shape[-1] == 1 else logits[:, -1]
                sorted_scores.extend(col.cpu().tolist())
                done = min(i + bs, total)
                if done >= next_log and done < total:
                    elapsed = time.time() - t_start
                    eta = elapsed * (total - done) / max(done, 1)
                    print(
                        f"  [{label}] {done:,}/{total:,} ({elapsed:.1f}s, ETA {eta:.0f}s)",
                        flush=True,
                    )
                    while next_log <= done:
                        next_log += log_interval

        scores = [0.0] * len(queries)
        for orig_idx, sc in zip(order, sorted_scores):
            scores[orig_idx] = sc
        return scores


def rrf_fuse(results_by_retriever: Dict[str, List[Tuple[int, float]]], k: int = 60) -> List[int]:
    scores: Dict[int, float] = {}
    for ranked in results_by_retriever.values():
        for rank, (cid, _) in enumerate(ranked, 1):
            if cid >= 0:
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda cid: (-scores[cid], cid))


def zscore_list(vals: Sequence[float]) -> List[float]:
    if not vals:
        return []
    mean_v = sum(vals) / len(vals)
    var_v = sum((v - mean_v) ** 2 for v in vals) / max(len(vals), 1)
    std_v = math.sqrt(var_v)
    if std_v < 1e-6:
        return [0.0] * len(vals)
    return [(v - mean_v) / std_v for v in vals]


def is_false_negative_candidate(
    passage_text: str,
    teacher_z: float,
    answer: str,
    bridge_entity: Optional[str],
    fn_z_threshold: float = 0.0,
) -> bool:
    """
    Gold 以外の候補チャンクが偽陰性（実は答えや中間実体を含む正解級チャンク）かを判定する。
    """
    if teacher_z < fn_z_threshold:
        return False
    p_norm = norm_for_match(passage_text)
    if not p_norm:
        return False
    ans_norm = norm_for_match(answer)
    if len(ans_norm) >= 2 and ans_norm in p_norm:
        return True
    if bridge_entity:
        b_norm = norm_for_match(bridge_entity)
        if len(b_norm) >= 2 and b_norm in p_norm:
            return True
    return False


def build_reranker_groups_from_scored_tasks(
    tasks: List[Dict[str, Any]],
    chunk_texts: Dict[int, str],
    ruri_scores: Dict[Tuple[str, int], float],
    bge_scores: Dict[Tuple[str, int], float],
    *,
    num_negatives: int = 11,
    num_hard_negatives: int = 6,
    fn_z_threshold: float = 0.0,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Counter]:
    """
    2者強教師 (0.55 * z_ruri + 0.45 * z_bge) と偽陰性除去を用いて、
    1正例 + 最大 M 負例の学習グループを構築する。
    """
    rng = random.Random(seed)
    stats = Counter()
    groups: List[Dict[str, Any]] = []

    for task in tasks:
        q_key = task["task_id"]
        query = task["query"]
        gold_cids = list(dict.fromkeys(int(c) for c in task["gold_cids"] if int(c) in chunk_texts))
        cand_cids = [int(c) for c in task["cand_cids"] if int(c) in chunk_texts]
        all_cids = list(dict.fromkeys(gold_cids + cand_cids))
        if not gold_cids or len(all_cids) < 2:
            stats["skip_insufficient_cands"] += 1
            continue

        r_raws = [ruri_scores.get((q_key, c), 0.0) for c in all_cids]
        b_raws = [bge_scores.get((q_key, c), 0.0) for c in all_cids]
        r_zs = zscore_list(r_raws)
        b_zs = zscore_list(b_raws)

        teacher_by_cid: Dict[int, float] = {}
        ruri_by_cid: Dict[int, float] = {}
        bge_by_cid: Dict[int, float] = {}
        for cid, rz, bz, rr, br in zip(all_cids, r_zs, b_zs, r_raws, b_raws):
            teacher_by_cid[cid] = 0.55 * rz + 0.45 * bz
            ruri_by_cid[cid] = rr
            bge_by_cid[cid] = br

        gold_set = set(gold_cids)
        clean_neg_cids: List[int] = []
        for cid in cand_cids:
            if cid in gold_set:
                continue
            if is_false_negative_candidate(
                chunk_texts[cid],
                teacher_by_cid[cid],
                answer=task.get("answer", ""),
                bridge_entity=task.get("bridge_entity"),
                fn_z_threshold=fn_z_threshold,
            ):
                stats["false_negatives_removed"] += 1
                continue
            clean_neg_cids.append(cid)

        if len(clean_neg_cids) < 2:
            stats["skip_too_few_clean_negs"] += 1
            continue

        # Hard negatives (教師スコア上位) + ランダム負例を混合
        clean_neg_cids.sort(key=lambda c: teacher_by_cid[c], reverse=True)
        hard_pool = clean_neg_cids[:num_hard_negatives]
        rest_pool = clean_neg_cids[num_hard_negatives:]
        rng.shuffle(rest_pool)
        n_rand = max(num_negatives - len(hard_pool), 0)
        selected_negs = hard_pool + rest_pool[:n_rand]
        if not selected_negs:
            continue

        for pos_cid in gold_cids:
            groups.append({
                "task_id": f"{q_key}_p{pos_cid}",
                "q_type": task["q_type"],
                "pass_type": task["pass_type"],
                "query": query,
                "supporting_titles": task.get("supporting_titles", []),
                "pos_cid": pos_cid,
                "pos_text": chunk_texts[pos_cid],
                "pos_teacher_z": round(float(teacher_by_cid[pos_cid]), 4),
                "pos_ruri_raw": round(float(ruri_by_cid[pos_cid]), 4),
                "pos_bge_raw": round(float(bge_by_cid[pos_cid]), 4),
                "negatives": [
                    {
                        "cid": ncid,
                        "text": chunk_texts[ncid],
                        "teacher_z": round(float(teacher_by_cid[ncid]), 4),
                        "ruri_raw": round(float(ruri_by_cid[ncid]), 4),
                        "bge_raw": round(float(bge_by_cid[ncid]), 4),
                    }
                    for ncid in selected_negs
                ],
            })
            stats[f"groups_{task['pass_type']}"] += 1
            stats["groups_total"] += 1

    return groups, stats


def sample_source_items(
    train_pool_path: str,
    max_items: int,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with open(train_pool_path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                r = json.loads(s)
                by_type[r["q_type"]].append(r)

    for lst in by_type.values():
        rng.shuffle(lst)

    selected: List[Dict[str, Any]] = []
    # マルチホップ & 比較型を優先全量に近く取得し、残りを single_hop で補完
    priority_caps = {
        "bridge_strict": len(by_type["bridge_strict"]),
        "bridge_relational": len(by_type["bridge_relational"]),
        "comparison_same_pred": len(by_type["comparison_same_pred"]),
        "comparison_cross_date": min(len(by_type["comparison_cross_date"]), 4500),
        "bridge_normal": min(len(by_type["bridge_normal"]), 8000),
    }
    for qt, cap in priority_caps.items():
        selected.extend(by_type[qt][:cap])

    rem = max(max_items - len(selected), 0)
    if rem > 0:
        selected.extend(by_type["single_hop"][:rem])

    if len(selected) > max_items:
        rng.shuffle(selected)
        selected = selected[:max_items]
    return selected


def ensure_hf_data(local_data: str, required_retrievers: Sequence[str]) -> None:
    chunks_dir = os.path.join(local_data, "data", "chunks")
    index_root = os.path.join(local_data, "index")
    offsets_file = os.path.join(index_root, "chunk_offsets.npy")
    selected_idx = [EMB_INDICES.get(r, r) for r in required_retrievers]
    missing = (
        not os.path.isdir(chunks_dir)
        or not any(f.startswith("chunks-") and f.endswith(".jsonl") for f in os.listdir(chunks_dir))
        or not os.path.isfile(offsets_file)
        or any(not os.path.isfile(os.path.join(index_root, s, "index_config.json")) for s in selected_idx)
    )
    if not missing:
        return

    from huggingface_hub import get_token, snapshot_download
    token = os.environ.get("HF_READ_TOKEN") or os.environ.get("HF_TOKEN") or get_token()
    if not token:
        try:
            from google.colab import userdata
            token = userdata.get("HF_READ_TOKEN")
        except Exception:
            token = None
    if token:
        os.environ["HF_TOKEN"] = token
    print(f"[Download] Fetching chunks and indices from {HF_REPO} -> {local_data}...", flush=True)
    snapshot_download(
        repo_id=HF_REPO,
        repo_type="dataset",
        revision=HF_REVISION,
        local_dir=local_data,
        allow_patterns=["data/chunks/chunks-*.jsonl", "index/chunk_offsets.npy"] + [f"index/{s}/*" for s in selected_idx],
        token=token,
    )


def split_train_val_disjoint(
    groups: List[Dict[str, Any]],
    val_ratio: float = 0.05,
    max_val: int = 1000,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    all_titles = sorted({t for g in groups for t in g.get("supporting_titles", []) if t})
    rng.shuffle(all_titles)
    val_title_target = max(1, int(len(all_titles) * val_ratio))
    val_titles = set(all_titles[:val_title_target])

    val_groups: List[Dict[str, Any]] = []
    train_groups: List[Dict[str, Any]] = []
    for g in groups:
        g_titles = set(g.get("supporting_titles", []))
        if g_titles and (g_titles & val_titles) and len(val_groups) < max_val:
            val_groups.append(g)
        else:
            train_groups.append(g)

    # 万一 val_titles と被っていた残余が train に入った場合の完全分離保証
    actual_val_titles = {t for g in val_groups for t in g.get("supporting_titles", []) if t}
    train_groups = [g for g in train_groups if not (set(g.get("supporting_titles", [])) & actual_val_titles)]
    rng.shuffle(train_groups)
    rng.shuffle(val_groups)
    return train_groups, val_groups


def run_self_test() -> None:
    print("=================================================================")
    print(" 🧪 【セルフテスト開始】 P2 Reranker 教師データ構築・偽陰性除去")
    print("=================================================================")
    tasks = [
        {
            "task_id": "t1_p1",
            "q_type": "bridge_strict",
            "pass_type": "pass1",
            "query": "映画Xの監督が設立したスタジオは？",
            "answer": "スタジオZ",
            "bridge_entity": "山田太郎",
            "supporting_titles": ["映画X", "スタジオZ"],
            "gold_cids": [1, 2],
            "cand_cids": [1, 2, 3, 4, 5],
        },
        {
            "task_id": "t1_p2",
            "q_type": "bridge_strict",
            "pass_type": "pass2",
            "query": "山田太郎が設立したスタジオは？",
            "answer": "スタジオZ",
            "bridge_entity": "山田太郎",
            "supporting_titles": ["映画X", "スタジオZ"],
            "gold_cids": [2],
            "cand_cids": [2, 3, 4, 5],
        },
    ]
    chunk_texts = {
        1: "映画X\n監督は山田太郎である。",
        2: "スタジオZ\n山田太郎によって設立された。",
        3: "別記事A\nスタジオZは別の賞も受賞した。",  # answer を含み高スコアなら偽陰性として除外
        4: "別記事B\n一般的な映画の歴史についての解説。",
        5: "別記事C\nアニメーション技術の発展について。",
    }
    ruri_sc = {
        ("t1_p1", 1): 3.0, ("t1_p1", 2): 2.5, ("t1_p1", 3): 2.8, ("t1_p1", 4): -1.0, ("t1_p1", 5): -2.0,
        ("t1_p2", 2): 3.2, ("t1_p2", 3): 2.9, ("t1_p2", 4): -1.5, ("t1_p2", 5): -2.2,
    }
    bge_sc = {
        ("t1_p1", 1): 2.5, ("t1_p1", 2): 2.0, ("t1_p1", 3): 2.4, ("t1_p1", 4): -1.2, ("t1_p1", 5): -1.8,
        ("t1_p2", 2): 3.0, ("t1_p2", 3): 2.6, ("t1_p2", 4): -1.0, ("t1_p2", 5): -2.0,
    }
    groups, st = build_reranker_groups_from_scored_tasks(
        tasks, chunk_texts, ruri_sc, bge_sc, num_negatives=4, num_hard_negatives=2, fn_z_threshold=0.0, seed=42
    )
    assert len(groups) == 3, f"Expected 3 groups (2 for p1 + 1 for p2), got {len(groups)}"
    assert st["false_negatives_removed"] >= 2
    for g in groups:
        neg_cids = {n["cid"] for n in g["negatives"]}
        assert 3 not in neg_cids, f"False negative cid=3 should be removed: {neg_cids}"
        assert g["pos_cid"] not in neg_cids

    tr, val = split_train_val_disjoint(groups + [{**groups[0], "task_id": "other", "supporting_titles": ["他記事"]}], val_ratio=0.5)
    assert len(tr) + len(val) > 0
    print(f"[PASS] 2者強教師(0.55*Ruri+0.45*BGE) & 偽陰性除去 & Pass1/Pass2構築: {dict(st)}")
    print("=================================================================")
    print(" 🎉 P2 教師データ構築 セルフテスト合格！")
    print("=================================================================")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6-P2: 2者強教師 + 偽陰性除去 Reranker 学習データ作成")
    parser.add_argument("--train_pool_jsonl", type=str, required=False, default=None, help="v3 訓練プール (rag_ltr_train_pool.jsonl)")
    parser.add_argument("--local_data", type=str, default="/content/rag_data", help="配布チャンク・インデックスディレクトリ")
    parser.add_argument("--out_dir", type=str, default="p2_reranker_data", help="出力ディレクトリ")
    parser.add_argument("--max_items", type=int, default=20000, help="抽出する元QA最大問数 (デフォルト: 20000)")
    parser.add_argument("--top_k_cand", type=int, default=30, help="1クエリあたりRRF候補数 (デフォルト: 30)")
    parser.add_argument("--num_negatives", type=int, default=11, help="1正例あたりの最大負例数 (デフォルト: 11)")
    parser.add_argument("--num_hard_negatives", type=int, default=6, help="うち教師スコア上位ハードネガティブ数")
    parser.add_argument("--rerank_batch_size", type=int, default=128, help="教師Rerankerバッチサイズ (G4=128推奨)")
    parser.add_argument("--embed_batch_size", type=int, default=64, help="Denseクエリエンコードバッチサイズ")
    parser.add_argument("--no_pass2_q2", action="store_true", help="Pass-2 Q2サブクエリタスクを含めない")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.train_pool_jsonl or not os.path.exists(args.train_pool_jsonl):
        raise FileNotFoundError(f"--train_pool_jsonl が見つかりません: {args.train_pool_jsonl}")

    os.makedirs(args.out_dir, exist_ok=True)
    ensure_hf_data(args.local_data, ["bm25-sudachi-c", "ruri", "bge"])

    items = sample_source_items(args.train_pool_jsonl, max_items=args.max_items, seed=args.seed)
    print(f"[*] 抽出元QA: {len(items):,} 問 | 内訳={dict(Counter(x['q_type'] for x in items))}", flush=True)

    # Pass-1 & Pass-2 タスクを構築
    tasks: List[Dict[str, Any]] = []
    for it in items:
        tasks.append({
            "task_id": f"{it['q_id']}__p1",
            "q_type": it["q_type"],
            "pass_type": "pass1",
            "query": it["question"],
            "answer": it.get("answer", ""),
            "bridge_entity": it.get("bridge_entity"),
            "supporting_titles": it.get("supporting_titles", []),
            "gold_cids": [int(c) for c in it["supporting_chunk_ids"]],
        })
        if (not args.no_pass2_q2) and it.get("hop2_question") and it.get("primary_chunk_id") is not None:
            tasks.append({
                "task_id": f"{it['q_id']}__p2",
                "q_type": it["q_type"],
                "pass_type": "pass2",
                "query": it["hop2_question"],
                "answer": it.get("answer", ""),
                "bridge_entity": it.get("bridge_entity"),
                "supporting_titles": it.get("supporting_titles", []),
                "gold_cids": [int(it["primary_chunk_id"])],
            })

    unique_queries = list(dict.fromkeys(t["query"] for t in tasks))
    print(f"[*] 構築タスク: {len(tasks):,} 件 (ユニーククエリ: {len(unique_queries):,})", flush=True)

    # 1. BM25 検索
    bm25 = BM25Searcher(os.path.join(args.local_data, "index", "bm25-sudachi-c"))
    bm25_res = bm25.search_batch(unique_queries, k=60, batch_size=128)
    del bm25
    gc.collect()

    # 2. Dense 検索 (Ruri + BGE)
    dense_res: Dict[str, Dict[str, List[Tuple[int, float]]]] = {}
    for rname in ("ruri", "bge"):
        dense_res[rname] = search_dense_index(
            os.path.join(args.local_data, "index", EMB_INDICES[rname]),
            EMBED_CONFIGS[rname],
            unique_queries,
            top_k=60,
            embed_bs=args.embed_batch_size,
            name=rname,
        )

    # 3. RRF 統合 & チャンク本文ロード
    union_cids: Set[int] = set()
    for t in tasks:
        q = t["query"]
        fused = rrf_fuse({
            "bm25": bm25_res.get(q, []),
            "ruri": dense_res["ruri"].get(q, []),
            "bge": dense_res["bge"].get(q, []),
        })
        cands = fused[:args.top_k_cand]
        t["cand_cids"] = cands
        union_cids.update(cands)
        union_cids.update(t["gold_cids"])

    del bm25_res, dense_res
    gc.collect()

    print(f"[*] 候補チャンク取得中: {len(union_cids):,} 件...", flush=True)
    store = ChunkStore(os.path.join(args.local_data, "data", "chunks"), os.path.join(args.local_data, "index"))
    fetched = store.get_chunks(sorted(union_cids))
    store.close()
    chunk_texts = {int(c["chunk_id"]): (c.get("title", "") + "\n" + c.get("text", "")) for c in fetched}

    # 4. 2者強教師 (Ruri + BGE のみ) 採点
    pair_keys: List[Tuple[str, int]] = []
    pair_queries: List[str] = []
    pair_passages: List[str] = []
    for t in tasks:
        gold_set = set(t["gold_cids"])
        all_cids = list(dict.fromkeys(t["gold_cids"] + [c for c in t["cand_cids"] if c not in gold_set]))
        for cid in all_cids:
            if cid in chunk_texts:
                pair_keys.append((t["task_id"], cid))
                pair_queries.append(t["query"])
                pair_passages.append(chunk_texts[cid])

    print(f"[*] 2者強教師 採点対象ペア数: {len(pair_keys):,} 件 (Qwen3-Reranker は除外)", flush=True)

    t1 = time.time()
    rr_ruri = TeacherReranker(RERANKER_CONFIGS["ruri"])
    ruri_vals = rr_ruri.score_pairs_batch(
        pair_queries, pair_passages, batch_size=args.rerank_batch_size, log_interval=100000, label="Teacher:Ruri"
    )
    del rr_ruri
    free_gpu()
    print(f"  [Teacher:Ruri] 採点完了 ({time.time() - t1:.1f}s)", flush=True)

    t2 = time.time()
    rr_bge = TeacherReranker(RERANKER_CONFIGS["bge"])
    bge_vals = rr_bge.score_pairs_batch(
        pair_queries, pair_passages, batch_size=args.rerank_batch_size, log_interval=100000, label="Teacher:BGE"
    )
    del rr_bge
    free_gpu()
    print(f"  [Teacher:BGE] 採点完了 ({time.time() - t2:.1f}s)", flush=True)

    ruri_scores = dict(zip(pair_keys, ruri_vals))
    bge_scores = dict(zip(pair_keys, bge_vals))

    # 5. 偽陰性除去 & 学習グループ構築 & タイトル非重複 Train/Val 分割
    groups, build_stats = build_reranker_groups_from_scored_tasks(
        tasks=tasks,
        chunk_texts=chunk_texts,
        ruri_scores=ruri_scores,
        bge_scores=bge_scores,
        num_negatives=args.num_negatives,
        num_hard_negatives=args.num_hard_negatives,
        seed=args.seed,
    )
    train_groups, val_groups = split_train_val_disjoint(groups, val_ratio=0.05, max_val=1000, seed=args.seed)

    train_path = os.path.join(args.out_dir, "p2_reranker_train.jsonl")
    val_path = os.path.join(args.out_dir, "p2_reranker_val.jsonl")
    for out_p, rows in ((train_path, train_groups), (val_path, val_groups)):
        with open(out_p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "train_pool_jsonl": args.train_pool_jsonl,
        "source_items": len(items),
        "tasks_count": len(tasks),
        "scored_pairs": len(pair_keys),
        "build_stats": dict(build_stats),
        "train_groups": len(train_groups),
        "val_groups": len(val_groups),
        "train_by_pass": dict(Counter(g["pass_type"] for g in train_groups)),
        "train_by_type": dict(Counter(g["q_type"] for g in train_groups)),
    }
    with open(os.path.join(args.out_dir, "p2_data_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[*] 保存完了: {train_path} / {val_path}")


if __name__ == "__main__":
    main()
