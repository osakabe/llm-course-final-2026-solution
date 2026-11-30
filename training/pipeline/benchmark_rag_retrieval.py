"""Benchmark baseline RAG retrieval, on-the-fly Graph+PPR, and set diversity on Colab.

Mirrors `rag_baseline.ipynb` retrieval/reranking logic against `/content/rag_data` and
measures Recall@K (Single-hop Recall@K, 2-hop Both-Found/Any-Found/Primary@K) plus
exact wall-clock timings for:
  1. Baseline BM25 + Dense (Ruri / BGE-M3 / Qwen3-Embedding) + RRF
  2. Neural Rerankers (Ruri / BGE / Qwen3)
  3. On-the-fly Local Graph PPR (zero corpus scan, zero pre-saved data)
  4. Runtime Title-Link Expansion + PPR (scans chunks once at startup, zero pre-saved files)
  5. Set Diversity (Title-Cap & MMR)
  6. Exports numeric candidate features for CatBoost / LightGBM / Linear / DPP experiments.

Never logs or prints raw QA text (Competition Rule 6.2).
"""

import argparse
from collections import Counter, defaultdict
import gc
import gzip
import json
import math
import os
import re
import sys
import time
import numpy as np


DEFAULT_EVAL_PATH = "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/rag_eval_splits/rag_eval_300.jsonl"
DEFAULT_OUT_DIR = "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/rag_benchmark_v1"
DEFAULT_LOCAL_DATA = "/content/rag_data"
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
    "qwen": {
        "model": "Qwen/Qwen3-Embedding-0.6B",
        "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        "query_prefix": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
        "pooling": "last",
        "normalize": True,
        "max_length": 8192,
        "trust_remote_code": False,
    },
}

EMB_INDICES = {
    "ruri": "ruri-v3-310m",
    "bge": "bge-m3",
    "qwen": "qwen3-embedding-0.6b",
}

RERANKER_CONFIGS = {
    "ruri": {
        "model": "cl-nagoya/ruri-v3-reranker-310m",
        "revision": "2c23c61a90583f0348880a2ffb2d7fd29e2d14f1",
        "kind": "cross_encoder",
        "max_length": 512,
        "batch_size": 16,
    },
    "bge": {
        "model": "BAAI/bge-reranker-v2-m3",
        "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        "kind": "cross_encoder",
        "max_length": 512,
        "batch_size": 16,
    },
    "qwen": {
        "model": "Qwen/Qwen3-Reranker-0.6B",
        "revision": "e61197ed45024b0ed8a2d74b80b4d909f1255473",
        "kind": "qwen3",
        "instruction": "Given a web search query, retrieve relevant passages that answer the query",
        "max_length": 1024,
        "batch_size": 16,
    },
}

GENERIC_TITLES = {
    "日本", "世界", "アメリカ", "アメリカ合衆国", "中国", "東京", "東京都", "大阪",
    "大阪府", "京都", "歴史", "地理", "音楽", "映画", "テレビ", "アニメ", "漫画",
    "スポーツ", "野球", "サッカー", "大学", "高校", "経済", "政治", "文化",
    "英語", "日本語", "一覧", "概要", "その他",
}


def free_gpu():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def pick_dtype(torch_mod):
    if not torch_mod.cuda.is_available():
        return torch_mod.float32
    major, _ = torch_mod.cuda.get_device_capability(0)
    return torch_mod.bfloat16 if major >= 8 else torch_mod.float16


_SUDACHI = None


def sudachi_tokenize(text):
    global _SUDACHI
    from sudachipy import Dictionary, Tokenizer
    if _SUDACHI is None:
        _SUDACHI = Dictionary().create()
    return [
        m.dictionary_form()
        for m in _SUDACHI.tokenize(text, Tokenizer.SplitMode.C)
        if m.part_of_speech()[0] not in {"空白", "補助記号"}
    ]


def simple_char_bigrams(text):
    cleaned = re.sub(r"\s+", "", text)
    if len(cleaned) < 2:
        return set(cleaned)
    return {cleaned[i:i + 2] for i in range(len(cleaned) - 1)}


def safe_tokenize_for_graph(text):
    """Fast token extractor for graph similarity (Sudachi if available else regex+bigrams)."""
    toks = re.findall(r"[A-Za-z0-9]+|[一-龥々ヶ]{2,}|[ァ-ヴー]{2,}", text)
    if toks:
        return set(toks)
    return simple_char_bigrams(text)


class ChunkStore:
    """Random-access reader matching `rag_baseline.ipynb` chunk_offsets.npy."""

    def __init__(self, chunks_dir, index_root):
        self.chunks_dir = chunks_dir
        self.chunk_files = sorted(
            f for f in os.listdir(chunks_dir) if f.startswith("chunks-") and f.endswith(".jsonl")
        )
        self.offsets = np.load(os.path.join(index_root, "chunk_offsets.npy"))
        self.n_chunks = len(self.offsets)
        self._handles = {}

    def get_chunks(self, chunk_ids):
        out = []
        for cid in chunk_ids:
            file_no, offset, length = self.offsets[int(cid)]
            name = self.chunk_files[int(file_no)]
            if name not in self._handles:
                self._handles[name] = open(os.path.join(self.chunks_dir, name), "rb")
            fh = self._handles[name]
            fh.seek(int(offset))
            out.append(json.loads(fh.read(int(length))))
        return out

    def scan_all_titles(self, log_every=100):
        """Scan distributed chunk files once to map title <-> chunk_ids cleanly."""
        title_to_cids = defaultdict(list)
        cid_to_title = [None] * self.n_chunks
        total_files = len(self.chunk_files)
        t0 = time.time()
        for idx, name in enumerate(self.chunk_files, 1):
            with open(os.path.join(self.chunks_dir, name), "rb") as f:
                for raw in f:
                    if not raw.strip():
                        continue
                    obj = json.loads(raw)
                    cid = int(obj["chunk_id"])
                    title = (obj.get("title") or "").strip()
                    if 0 <= cid < self.n_chunks:
                        cid_to_title[cid] = title
                    if title:
                        title_to_cids[title].append(cid)
            if log_every and (idx % log_every == 0 or idx == total_files):
                print(f"  [TitleIndex] Scanned {idx}/{total_files} chunk files ({time.time() - t0:.1f}s)", flush=True)
        return cid_to_title, dict(title_to_cids)

    def close(self):
        for fh in self._handles.values():
            fh.close()
        self._handles.clear()


class BM25Searcher:
    def __init__(self, path, k1=1.2, b=0.75):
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

    def search(self, query, k=150):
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

    def search_batch(self, queries, k=150, batch_size=128):
        if not queries:
            return {}
        out = {}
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

            top_k = min(k, self.n)
            for start in range(0, len(queries), batch_size):
                bq = queries[start:start + batch_size]
                q_mat = torch.zeros((self.n_vocab, len(bq)), dtype=torch.float32)
                has_terms = []
                for bi, q in enumerate(bq):
                    terms = {self.vocab[t] for t in sudachi_tokenize(q) if t in self.vocab}
                    has_terms.append(bool(terms))
                    if terms:
                        q_mat[list(terms), bi] = 1.0
                q_gpu = q_mat.to("cuda", non_blocking=True)
                scores = torch.sparse.mm(csr_gpu, q_gpu).T
                vals, idxs = torch.topk(scores, k=top_k, dim=1)
                vals_cpu = vals.cpu().tolist()
                idxs_cpu = idxs.cpu().tolist()
                for bi, q in enumerate(bq):
                    if not has_terms[bi]:
                        out[q] = []
                    else:
                        out[q] = [(int(d), float(v)) for d, v in zip(idxs_cpu[bi], vals_cpu[bi]) if v > 0.0]
            del csr_gpu, q_gpu, scores, vals, idxs
            free_gpu()
            print(f"  [BM25-GPU] {len(queries):,} queries in {time.time() - t0:.1f}s", flush=True)
            return out
        except Exception as exc:
            print(f"  [BM25] GPU batch fallback to CPU ({exc})", flush=True)
            for q in queries:
                out[q] = self.search(q, k=k)
            return out


class Encoder:
    def __init__(self, spec):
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

    def encode(self, texts, batch_size=16):
        import torch
        import torch.nn.functional as F
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda idx: len(texts[idx]))
        sorted_texts = [texts[idx] for idx in order]
        out = []
        with torch.inference_mode():
            for i in range(0, len(sorted_texts), batch_size):
                batch = [self.prefix + t for t in sorted_texts[i:i + batch_size]]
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
                elif pooling == "last":
                    pos = mask.sum(1) - 1
                    vec = hidden[torch.arange(len(batch), device=hidden.device), pos]
                else:
                    raise ValueError(f"Unknown pooling: {pooling}")
                if self.spec["normalize"]:
                    vec = F.normalize(vec.float(), p=2, dim=1)
                out.append(vec.cpu().numpy())
        stacked = np.vstack(out).astype(np.float32)
        restored = np.empty_like(stacked)
        restored[order] = stacked
        return restored


def search_dense_index(folder, spec, queries, top_k=150, embed_bs=16, query_bs=1200, name=""):
    import torch
    tag = f"Dense:{name}" if name else "Dense"
    files = sorted(
        (int(m.group(1)), name)
        for name in os.listdir(folder)
        for m in [re.fullmatch(r"emb_(\d+)\.npy", name)]
        if m
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    print(f"  [{tag}] Loading encoder {spec['model']} ({device})...", flush=True)
    encoder = Encoder(spec)
    print(f"  [{tag}] Encoding {len(queries)} unique queries (batch={embed_bs})...", flush=True)
    q_array = encoder.encode(queries, batch_size=embed_bs)
    del encoder
    free_gpu()

    q_gpu = torch.from_numpy(q_array).to(device)
    best_scores = torch.full((len(queries), top_k), -torch.inf, device=device)
    best_ids = torch.full((len(queries), top_k), -1, device=device, dtype=torch.long)
    offset = 0
    n_shards = len(files)
    log_step = max(1, n_shards // 5)
    print(f"  [{tag}] Searching {n_shards} index shards...", flush=True)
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
        if shard_idx % log_step == 0 or shard_idx == n_shards:
            print(f"  [{tag}] Shard {shard_idx}/{n_shards} ({time.time() - t0:.1f}s)", flush=True)
    ids_list = best_ids.cpu().tolist()
    scores_list = best_scores.cpu().tolist()
    del q_gpu, best_scores, best_ids
    free_gpu()
    return {queries[i]: list(zip(ids_list[i], scores_list[i])) for i in range(len(queries))}


class Reranker:
    QWEN3_PREFIX = (
        "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
        'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    )
    QWEN3_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, spec):
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
        self.spec = spec
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = pick_dtype(torch)
        self.fp32 = dtype == torch.float32
        if spec["kind"] == "qwen3":
            self.tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"], padding_side="left")
            self.model = AutoModelForCausalLM.from_pretrained(spec["model"], revision=spec["revision"], dtype=dtype).to(self.device).eval()
            self.no_yes = [self.tokenizer.convert_tokens_to_ids(t) for t in ("no", "yes")]
            self.prefix = self.tokenizer.encode(self.QWEN3_PREFIX, add_special_tokens=False)
            self.suffix = self.tokenizer.encode(self.QWEN3_SUFFIX, add_special_tokens=False)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"])
            self.model = AutoModelForSequenceClassification.from_pretrained(spec["model"], revision=spec["revision"], dtype=dtype).to(self.device).eval()

    def score(self, query, passages, batch_size=None):
        import torch
        if not passages:
            return []
        bs = batch_size or self.spec["batch_size"]
        # Sort passages by character length to minimize padding waste, then restore original order
        order = sorted(range(len(passages)), key=lambda idx: len(passages[idx]))
        sorted_passages = [passages[idx] for idx in order]
        sorted_scores = []
        with torch.inference_mode():
            for i in range(0, len(sorted_passages), bs):
                batch = sorted_passages[i:i + bs]
                if self.spec["kind"] == "qwen3":
                    texts = [f"<Instruct>: {self.spec['instruction']}\n<Query>: {query}\n<Document>: {p}" for p in batch]
                    enc = self.tokenizer(
                        texts, padding=False, truncation="longest_first", return_attention_mask=False,
                        max_length=self.spec["max_length"] - len(self.prefix) - len(self.suffix),
                    )
                    enc["input_ids"] = [self.prefix + ids + self.suffix for ids in enc["input_ids"]]
                    tok = self.tokenizer.pad(enc, padding=True, return_tensors="pt").to(self.device)
                    logits = self.model(**tok, logits_to_keep=1).logits[:, -1, self.no_yes].float()
                    col = torch.softmax(logits, dim=1)[:, 1]
                else:
                    tok = self.tokenizer(
                        [query] * len(batch), batch, padding=True, truncation=True,
                        max_length=self.spec["max_length"], return_tensors="pt"
                    ).to(self.device)
                    logits = self.model(**tok).logits.float()
                    col = logits[:, 0] if logits.shape[-1] == 1 else logits[:, -1]
                if not torch.isfinite(logits).all() and not self.fp32:
                    self.model.float()
                    self.fp32 = True
                    return self.score(query, passages, batch_size=bs)
                sorted_scores.extend(col.cpu().tolist())
        scores = [0.0] * len(passages)
        for orig_idx, sc in zip(order, sorted_scores):
            scores[orig_idx] = sc
        return scores

    def score_pairs_batch(self, queries, passages, batch_size=None):
        import torch
        if not passages:
            return []
        bs = batch_size or self.spec["batch_size"]
        order = sorted(range(len(passages)), key=lambda idx: len(passages[idx]) + len(queries[idx]))
        sorted_q = [queries[idx] for idx in order]
        sorted_p = [passages[idx] for idx in order]
        sorted_scores = []
        with torch.inference_mode():
            for i in range(0, len(sorted_p), bs):
                bq = sorted_q[i:i + bs]
                bp = sorted_p[i:i + bs]
                if self.spec["kind"] == "qwen3":
                    texts = [f"<Instruct>: {self.spec['instruction']}\n<Query>: {q}\n<Document>: {p}" for q, p in zip(bq, bp)]
                    enc = self.tokenizer(
                        texts, padding=False, truncation="longest_first", return_attention_mask=False,
                        max_length=self.spec["max_length"] - len(self.prefix) - len(self.suffix),
                    )
                    enc["input_ids"] = [self.prefix + ids + self.suffix for ids in enc["input_ids"]]
                    tok = self.tokenizer.pad(enc, padding=True, return_tensors="pt").to(self.device)
                    logits = self.model(**tok, logits_to_keep=1).logits[:, -1, self.no_yes].float()
                    col = torch.softmax(logits, dim=1)[:, 1]
                else:
                    tok = self.tokenizer(
                        bq, bp, padding=True, truncation=True,
                        max_length=self.spec["max_length"], return_tensors="pt"
                    ).to(self.device)
                    logits = self.model(**tok).logits.float()
                    col = logits[:, 0] if logits.shape[-1] == 1 else logits[:, -1]
                if not torch.isfinite(logits).all() and not self.fp32:
                    self.model.float()
                    self.fp32 = True
                    return self.score_pairs_batch(queries, passages, batch_size=bs)
                sorted_scores.extend(col.cpu().tolist())
        scores = [0.0] * len(passages)
        for orig_idx, sc in zip(order, sorted_scores):
            scores[orig_idx] = sc
        return scores


def rrf_fuse(results_by_retriever, k=60):
    scores = {}
    for ranked in results_by_retriever.values():
        for rank, (cid, _) in enumerate(ranked, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    ranked_cids = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return [(cid, scores[cid]) for cid in ranked_cids]


class FastTitleMatcher:
    """Fast longest-non-overlapping Wikipedia title matcher using a 2-char prefix index."""

    def __init__(self, title_to_cids, min_len=2, max_title_df=300):
        self.title_idf = {}
        self.by_prefix = defaultdict(list)
        for title, cids in title_to_cids.items():
            clean = title.strip()
            if len(clean) < min_len or clean in GENERIC_TITLES or clean.isdigit():
                continue
            if len(cids) > max_title_df:
                continue
            self.title_idf[clean] = 1.0 / math.log(2.0 + len(cids))
            self.by_prefix[clean[:2]].append(clean)
        for p in self.by_prefix:
            self.by_prefix[p].sort(key=len, reverse=True)

    def find_mentioned_titles(self, text, exclude_title=None, max_hits=25):
        """Find mentioned article titles cleanly without substring double-counting."""
        hits = {}
        n = len(text)
        i = 0
        while i < n - 1:
            cands = self.by_prefix.get(text[i:i + 2])
            matched = None
            if cands:
                for t in cands:
                    if t == exclude_title:
                        continue
                    if text.startswith(t, i):
                        # Avoid partial ASCII/digit boundary collisions (e.g., "AI" inside "AIBO"),
                        # while allowing Japanese particles like "市長Zは".
                        if t[-1].isascii() and t[-1].isalnum() and i + len(t) < n and text[i + len(t)].isascii() and text[i + len(t)].isalnum():
                            continue
                        if t[0].isascii() and t[0].isalnum() and i > 0 and text[i - 1].isascii() and text[i - 1].isalnum():
                            continue
                        matched = t
                        break
            if matched:
                hits[matched] = self.title_idf[matched]
                i += len(matched)
                if len(hits) >= max_hits:
                    break
            else:
                i += 1
        return hits


def run_ppr(seed_scores, edges, alpha=0.55, n_iter=15):
    """Run Personalized PageRank over a candidate subgraph.

    seed_scores: dict[cid, float >= 0]
    edges: dict[cid, list[(nbr_cid, weight)]]
    """
    nodes = list(seed_scores.keys())
    if not nodes:
        return {}
    idx = {cid: i for i, cid in enumerate(nodes)}
    n = len(nodes)
    p = np.array([max(0.0, float(seed_scores[c])) for c in nodes], dtype=np.float64)
    p_sum = p.sum()
    p = (p / p_sum) if p_sum > 0 else np.full(n, 1.0 / n, dtype=np.float64)

    # Row-stochastic transition matrix P (row u -> col v probability)
    mat = np.zeros((n, n), dtype=np.float64)
    for u_cid, nbrs in edges.items():
        ui = idx.get(u_cid)
        if ui is None:
            continue
        for v_cid, w in nbrs:
            vi = idx.get(v_cid)
            if vi is not None and vi != ui and w > 0:
                mat[ui, vi] += float(w)
    row_sums = mat.sum(axis=1, keepdims=True)
    dangling = (row_sums[:, 0] == 0)
    non_dangling = ~dangling
    mat[non_dangling] /= row_sums[non_dangling]

    v = p.copy()
    for _ in range(n_iter):
        dangling_mass = float(v[dangling].sum())
        v = alpha * (v @ mat + dangling_mass * p) + (1.0 - alpha) * p
    return {nodes[i]: float(v[i]) for i in range(n)}


def build_local_graph_and_ppr(
    query_text,
    candidate_chunks,
    seed_map,
    alpha=0.55,
    n_iter=15,
    include_lexical=True,
):
    """Method A: Zero-corpus-scan on-the-fly graph over retrieved candidate chunks."""
    cids = [int(c["chunk_id"]) for c in candidate_chunks]
    titles = [(c.get("title") or "").strip() for c in candidate_chunks]
    texts = [(c.get("text") or "") for c in candidate_chunks]
    tokens = [safe_tokenize_for_graph(titles[i] + " " + texts[i]) for i in range(len(cids))] if include_lexical else None
    q_toks = safe_tokenize_for_graph(query_text) if include_lexical else set()

    # Compute local IDF among titles present in this candidate subgraph
    title_counts = Counter(t for t in titles if t)
    edges = defaultdict(list)

    n = len(cids)
    for i in range(n):
        ti = titles[i]
        for j in range(i + 1, n):
            tj = titles[j]
            sym_w = 0.0
            if ti and ti == tj:
                sym_w += 0.8 if abs(cids[i] - cids[j]) <= 2 else 0.4
            if include_lexical and tokens[i] and tokens[j]:
                inter = tokens[i] & tokens[j]
                if len(inter) >= 3:
                    non_q_inter = len(inter - q_toks)
                    if non_q_inter >= 2:
                        jac = non_q_inter / math.sqrt(len(tokens[i]) * len(tokens[j]))
                        sym_w += 0.6 * jac
            w_ij = sym_w
            w_ji = sym_w
            # Directed-dominant title-mention link: high-seed chunk i mentioning title j
            # pushes probability forward to j without letting distractors that merely
            # repeat the query subject siphon mass backward from i.
            if tj and len(tj) >= 2 and tj not in GENERIC_TITLES and tj != ti and tj in texts[i]:
                mw = 1.2 / math.log(2.0 + title_counts[tj])
                w_ij += mw
                w_ji += 0.10 * mw
            if ti and len(ti) >= 2 and ti not in GENERIC_TITLES and ti != tj and ti in texts[j]:
                mw = 1.2 / math.log(2.0 + title_counts[ti])
                w_ji += mw
                w_ij += 0.10 * mw
            if w_ij > 0:
                edges[cids[i]].append((cids[j], w_ij))
            if w_ji > 0:
                edges[cids[j]].append((cids[i], w_ji))

    return run_ppr(seed_map, edges, alpha=alpha, n_iter=n_iter)


def expand_candidates_by_titles(
    query_text,
    initial_ranked_cids,
    chunk_map,
    seed_map,
    title_matcher,
    title_to_cids,
    chunk_store,
    top_m_seeds=15,
    max_cids_per_title=2,
    expand_budget=60,
):
    """Method B: Expand 1-hop Wikipedia article links mentioned inside top-M chunks."""
    mentioned_scores = Counter()
    existing_titles = {(chunk_map[c].get("title") or "").strip() for c in initial_ranked_cids[:10] if c in chunk_map}
    for rank_idx, cid in enumerate(initial_ranked_cids[:top_m_seeds], 1):
        c = chunk_map.get(cid)
        if not c:
            continue
        t_cur = (c.get("title") or "").strip()
        seed_w = max(seed_map.get(cid, 0.0), 1.0 / (5.0 + rank_idx))
        hits = title_matcher.find_mentioned_titles(c.get("text", ""), exclude_title=t_cur)
        for m_title, idf_w in hits.items():
            # Slightly prefer articles not already dominating top-10
            novelty = 1.25 if m_title not in existing_titles else 0.7
            mentioned_scores[m_title] += seed_w * idf_w * novelty

    q_toks = safe_tokenize_for_graph(query_text)
    initial_set = set(initial_ranked_cids)
    new_cids = []
    for title, _ in mentioned_scores.most_common(40):
        for cid in title_to_cids.get(title, [])[:max_cids_per_title]:
            if cid not in initial_set and cid not in chunk_map:
                new_cids.append(cid)
                if len(new_cids) >= expand_budget:
                    break
        if len(new_cids) >= expand_budget:
            break

    if new_cids:
        for obj in chunk_store.get_chunks(new_cids):
            chunk_map[int(obj["chunk_id"])] = obj

    # Seed new nodes gently using lexical overlap with query + 0.05 of max initial
    max_seed = max(seed_map.values()) if seed_map else 1.0
    expanded_seeds = dict(seed_map)
    for cid in new_cids:
        c = chunk_map.get(cid)
        if not c:
            expanded_seeds[cid] = 0.0
            continue
        c_toks = safe_tokenize_for_graph((c.get("title") or "") + " " + (c.get("text") or ""))
        q_bonus = (len(q_toks & c_toks) / max(1, len(q_toks))) if q_toks else 0.0
        expanded_seeds[cid] = 0.02 * max_seed + 0.08 * max_seed * q_bonus

    all_cids = list(initial_ranked_cids) + new_cids
    all_chunks = [chunk_map[c] for c in all_cids if c in chunk_map]
    return all_chunks, expanded_seeds, len(new_cids)


def select_title_capped(ordered_cids, chunk_map, max_per_title_top5=2, top_k=10):
    """Prevent one Wikipedia article from monopolizing Top-5 slots."""
    selected = []
    deferred = []
    title_cnt = Counter()
    for cid in ordered_cids:
        t = (chunk_map.get(cid, {}).get("title") or "").strip()
        cap = max_per_title_top5 if len(selected) < 5 else max_per_title_top5 + 1
        if t and title_cnt[t] >= cap:
            deferred.append(cid)
            continue
        selected.append(cid)
        if t:
            title_cnt[t] += 1
        if len(selected) >= top_k:
            return selected
    for cid in deferred:
        selected.append(cid)
        if len(selected) >= top_k:
            break
    return selected[:top_k]


def select_mmr_diversity(scores_map, chunk_map, top_k=10, lam=0.30):
    """Greedy MMR / DPP-style diversity selection penalizing same-article & token overlap."""
    cands = sorted(scores_map.keys(), key=lambda c: (-scores_map[c], c))
    if not cands:
        return []
    vals = np.array([scores_map[c] for c in cands], dtype=np.float64)
    std = float(vals.std()) or 1.0
    mean = float(vals.mean())
    z = {c: (scores_map[c] - mean) / std for c in cands}

    tok_cache = {
        c: safe_tokenize_for_graph((chunk_map[c].get("title") or "") + " " + (chunk_map[c].get("text") or ""))
        for c in cands if c in chunk_map
    }
    selected = []
    remaining = set(cands)
    while remaining and len(selected) < top_k:
        best_c = None
        best_val = -1e18
        for c in remaining:
            rel = z[c]
            red = 0.0
            if selected:
                tc = (chunk_map.get(c, {}).get("title") or "").strip()
                t_c = tok_cache.get(c, set())
                for s in selected:
                    ts = (chunk_map.get(s, {}).get("title") or "").strip()
                    same_t = 1.0 if (tc and tc == ts) else 0.0
                    t_s = tok_cache.get(s, set())
                    jac = (len(t_c & t_s) / max(1, len(t_c | t_s))) if (t_c or t_s) else 0.0
                    red = max(red, 0.7 * same_t + 0.3 * jac)
            val = rel - lam * red
            if val > best_val:
                best_val = val
                best_c = c
        selected.append(best_c)
        remaining.remove(best_c)
    return selected


def compute_metrics_table(eval_items, predictions_by_method, ks=(3, 5, 6, 7, 8, 10, 20, 100)):
    """Compute Single-hop Recall@K and 2-hop Both/Any/Primary@K grouped by q_type."""
    out = {}
    groups = sorted({it["q_type"] for it in eval_items})
    group_map = {"overall": eval_items}
    for g in groups:
        group_map[g] = [it for it in eval_items if it["q_type"] == g]
    group_map["all_2hop"] = [it for it in eval_items if len(it["supporting_chunk_ids"]) >= 2]

    for method, pred_map in predictions_by_method.items():
        method_res = {}
        for gname, items in group_map.items():
            if not items:
                continue
            stats = {"n": len(items)}
            for k in ks:
                both_hits = 0
                any_hits = 0
                primary_hits = 0
                for it in items:
                    preds = pred_map.get(it["q_id"], [])[:k]
                    pset = set(preds)
                    supp = set(it["supporting_chunk_ids"])
                    prim = int(it["primary_chunk_id"])
                    if supp and supp.issubset(pset):
                        both_hits += 1
                    if supp & pset:
                        any_hits += 1
                    if prim in pset:
                        primary_hits += 1
                n = len(items)
                stats[f"both@{k}"] = round(both_hits / n, 4)
                stats[f"any@{k}"] = round(any_hits / n, 4)
                stats[f"primary@{k}"] = round(primary_hits / n, 4)
            method_res[gname] = stats
        out[method] = method_res
    return out


def z_normalize_map(score_map):
    if not score_map:
        return {}
    vals = np.array(list(score_map.values()), dtype=np.float64)
    mean = float(vals.mean())
    std = float(vals.std()) or 1.0
    return {k: (v - mean) / std for k, v in score_map.items()}


def minmax_normalize_map(score_map):
    if not score_map:
        return {}
    vals = list(score_map.values())
    lo, hi = min(vals), max(vals)
    if hi <= lo:
        return {k: 0.0 for k in score_map}
    return {k: (v - lo) / (hi - lo) for k, v in score_map.items()}


def run_self_test():
    """Verify PPR local, title expansion, set diversity, and metrics on mock corpus."""
    mock_chunks = [
        {"chunk_id": 10, "title": "都市X", "text": "都市Xは地域Yにある中心都市で、市長Zは2020年に就任した。AIBOがある。"},
        {"chunk_id": 11, "title": "都市X", "text": "都市Xの人口は50万人である。"},
        {"chunk_id": 12, "title": "都市X", "text": "都市Xの鉄道網は発達している。"},
        {"chunk_id": 20, "title": "市長Z", "text": "市長Zは1975年生まれで、地域Y出身である。"},
        {"chunk_id": 30, "title": "他記事", "text": "他記事は無関係な内容だが都市Xという語だけ少し含む。"},
        {"chunk_id": 40, "title": "AI", "text": "AIは人工知能である。"},
    ]
    chunk_map = {c["chunk_id"]: c for c in mock_chunks}
    title_to_cids = defaultdict(list)
    for c in mock_chunks:
        title_to_cids[c["title"]].append(c["chunk_id"])

    matcher = FastTitleMatcher(dict(title_to_cids), min_len=2, max_title_df=100)
    hits = matcher.find_mentioned_titles(mock_chunks[0]["text"], exclude_title="都市X")
    assert "市長Z" in hits, f"Expected 市長Z in hits, got {hits}"
    assert "AI" not in hits, f"Did not expect AI to match inside AIBO, got {hits}"

    # Initially chunk 20 (市長Z) is NOT in top-3 [10, 11, 12], or has weak initial seed
    init_cids = [10, 11, 12, 30]
    local_map = {c: chunk_map[c] for c in init_cids}
    seed_map = {10: 0.60, 11: 0.25, 12: 0.10, 30: 0.05}

    # Test Title Expansion + PPR pulling chunk 20 into candidates and boosting it
    class MockStore:
        def get_chunks(self, cids):
            return [chunk_map[c] for c in cids if c in chunk_map]

    exp_chunks, exp_seeds, n_new = expand_candidates_by_titles(
        "都市Xの市長の生まれ年は？", init_cids, local_map, seed_map,
        matcher, dict(title_to_cids), MockStore(), top_m_seeds=3, expand_budget=10,
    )
    assert n_new == 1 and any(c["chunk_id"] == 20 for c in exp_chunks)

    ppr_scores = build_local_graph_and_ppr("都市Xの市長の生まれ年は？", exp_chunks, exp_seeds, alpha=0.65, n_iter=15)
    assert ppr_scores[20] > ppr_scores[30], f"Expected chunk 20 > 30, got {ppr_scores}"

    # Test Title Cap & MMR breaking same-title monopoly [10, 11, 12] so chunk 20 enters Top-3
    capped = select_title_capped([10, 11, 12, 20, 30], chunk_map, max_per_title_top5=2, top_k=5)
    assert 20 in capped[:3], f"Expected chunk 20 in top-3 after title cap, got {capped}"

    mmr_res = select_mmr_diversity({10: 0.9, 11: 0.85, 12: 0.82, 20: 0.70, 30: 0.20}, chunk_map, top_k=3, lam=0.8)
    assert 20 in mmr_res, f"Expected chunk 20 in MMR top-3, got {mmr_res}"

    eval_items = [{
        "q_id": "t1", "q_type": "bridge_strict", "supporting_chunk_ids": [10, 20], "primary_chunk_id": 20
    }]
    metrics = compute_metrics_table(eval_items, {"mmr": {"t1": mmr_res}}, ks=(3, 5))
    assert metrics["mmr"]["overall"]["both@3"] == 1.0
    print("SELF_TEST_PASSED:", json.dumps(metrics, ensure_ascii=False))


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="Benchmark RAG baseline + PPR + Set Diversity in Colab.")
    parser.add_argument("--eval_path", default=DEFAULT_EVAL_PATH)
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--local_data", default=DEFAULT_LOCAL_DATA)
    parser.add_argument("--retrievers", default="bm25,ruri,bge,qwen")
    parser.add_argument("--rerankers", default="ruri,bge,qwen", help="Comma-separated: ruri,bge,qwen")
    parser.add_argument("--top_k_per_retriever", type=int, default=150)
    parser.add_argument("--rerank_candidates", type=int, default=100)
    parser.add_argument("--embed_batch_size", type=int, default=16)
    parser.add_argument("--rerank_batch_size", type=int, default=16)
    parser.add_argument("--skip_title_expansion", action="store_true")
    parser.add_argument("--rerank_expanded", action="store_true", help="Also run first reranker on title-expanded candidates.")
    parser.add_argument("--download_if_missing", action="store_true")
    parser.add_argument("--hf_token", default="", help="Hugging Face read token (falls back to HF_READ_TOKEN / HF_TOKEN / hf cache).")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    os.makedirs(args.out_dir, exist_ok=True)
    hw_info = {"cpu_count": os.cpu_count(), "device": "cpu", "gpu_name": None, "gpu_vram_gb": None}
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            hw_info = {
                "cpu_count": os.cpu_count(),
                "device": "cuda",
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_vram_gb": round(props.total_memory / (1024 ** 3), 2),
                "cuda_capability": f"{props.major}.{props.minor}",
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
                "torch_version": torch.__version__,
            }
    except Exception:
        pass
    print(f"[Hardware] {hw_info}", flush=True)

    eval_items = []
    with open(args.eval_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                eval_items.append(json.loads(line))
    if args.limit > 0:
        eval_items = eval_items[:args.limit]
    print(f"[Eval] Loaded {len(eval_items)} items (types: {dict(Counter(x['q_type'] for x in eval_items))})")

    retrievers = [x.strip() for x in args.retrievers.split(",") if x.strip()]
    reranker_names = [x.strip() for x in args.rerankers.split(",") if x.strip()]
    dense_names = [r for r in retrievers if r != "bm25"]

    selected = (["bm25-sudachi-c"] if "bm25" in retrievers else []) + [EMB_INDICES[d] for d in dense_names]
    chunks_dir = os.path.join(args.local_data, "data", "chunks")
    index_root = os.path.join(args.local_data, "index")
    offsets_file = os.path.join(index_root, "chunk_offsets.npy")
    missing_pieces = (
        not os.path.isdir(chunks_dir)
        or not any(f.startswith("chunks-") and f.endswith(".jsonl") for f in os.listdir(chunks_dir))
        or not os.path.isfile(offsets_file)
        or any(not os.path.isfile(os.path.join(index_root, s, "index_config.json")) for s in selected)
    )
    if missing_pieces:
        if not args.download_if_missing:
            raise FileNotFoundError(
                f"Missing chunks or index files under {args.local_data}. Re-run with --download_if_missing and HF_READ_TOKEN set."
            )
        from huggingface_hub import get_token, snapshot_download
        token = args.hf_token.strip() or os.environ.get("HF_READ_TOKEN") or os.environ.get("HF_TOKEN") or get_token()
        if not token:
            try:
                from google.colab import userdata
                token = userdata.get("HF_READ_TOKEN")
            except Exception:
                token = None
        if not token:
            raise RuntimeError(
                "Hugging Face token not found. Set os.environ['HF_TOKEN'] = userdata.get('HF_READ_TOKEN') "
                "in a Colab Python cell or pass --hf_token."
            )
        os.environ["HF_TOKEN"] = token
        t_dl = time.time()
        print(f"[Download] Fetching missing chunks/indices to {args.local_data} ...", flush=True)
        snapshot_download(
            repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION, local_dir=args.local_data,
            allow_patterns=["data/chunks/chunks-*.jsonl", "index/chunk_offsets.npy"] + [f"index/{s}/*" for s in selected],
            token=token,
        )
        print(f"[Download] Finished in {time.time() - t_dl:.1f}s", flush=True)

    chunk_store = ChunkStore(chunks_dir, index_root)
    queries = [it["question"] for it in eval_items]
    unique_queries = list(dict.fromkeys(queries))

    timings = {}
    search_results = {r: {} for r in retrievers}

    # 1. BM25
    if "bm25" in retrievers:
        t0 = time.time()
        print("[BM25] Loading index into memory...", flush=True)
        bm25 = BM25Searcher(os.path.join(index_root, "bm25-sudachi-c"))
        t_load = time.time() - t0
        print(f"[BM25] Searching {len(unique_queries)} unique queries (loaded in {t_load:.1f}s)...", flush=True)
        t1 = time.time()
        for idx_q, q in enumerate(unique_queries, 1):
            search_results["bm25"][q] = bm25.search(q, k=args.top_k_per_retriever)
            if idx_q % 300 == 0 or idx_q == len(unique_queries):
                print(f"  [BM25] {idx_q}/{len(unique_queries)} queries ({time.time() - t1:.1f}s)", flush=True)
        timings["bm25_load_s"] = round(t_load, 2)
        timings["bm25_search_s"] = round(time.time() - t1, 2)
        del bm25
        print(f"[BM25] load={timings['bm25_load_s']}s search={timings['bm25_search_s']}s", flush=True)

    # 2. Dense retrievers
    for name in dense_names:
        t0 = time.time()
        print(f"[Dense:{name}] Starting dense retrieval ({len(unique_queries)} unique queries)...", flush=True)
        res = search_dense_index(
            os.path.join(index_root, EMB_INDICES[name]), EMBED_CONFIGS[name],
            unique_queries, top_k=args.top_k_per_retriever, embed_bs=args.embed_batch_size, name=name,
        )
        search_results[name] = res
        timings[f"dense_{name}_s"] = round(time.time() - t0, 2)
        print(f"[Dense:{name}] time={timings[f'dense_{name}_s']}s", flush=True)

    # 3. Fusion (RRF) & candidate union
    t0 = time.time()
    rrf_by_qid = {}
    union_cids_all = set()
    rank_maps = {it["q_id"]: {r: {} for r in retrievers} for it in eval_items}
    score_maps = {it["q_id"]: {r: {} for r in retrievers} for it in eval_items}

    for it in eval_items:
        qid, q = it["q_id"], it["question"]
        per_ret = {r: search_results[r].get(q, []) for r in retrievers}
        for r, lst in per_ret.items():
            for rank_i, (cid, sc) in enumerate(lst, 1):
                rank_maps[qid][r][cid] = rank_i
                score_maps[qid][r][cid] = sc
        fused = rrf_fuse(per_ret, k=60)
        rrf_by_qid[qid] = fused
        for cid, _ in fused[:args.rerank_candidates]:
            union_cids_all.add(cid)
    timings["rrf_fuse_s"] = round(time.time() - t0, 3)

    t0 = time.time()
    print(f"[Chunks] Fetching {len(union_cids_all)} candidate chunks...", flush=True)
    fetched = chunk_store.get_chunks(sorted(union_cids_all))
    global_chunk_map = {int(c["chunk_id"]): c for c in fetched}
    timings["fetch_chunks_s"] = round(time.time() - t0, 2)
    print(f"[Chunks] Fetched {len(global_chunk_map)} unique candidate chunks in {timings['fetch_chunks_s']}s", flush=True)

    # 4. Neural Rerankers
    rerank_scores = {rname: {} for rname in reranker_names}
    for rname in reranker_names:
        t0 = time.time()
        print(f"[Rerank:{rname}] Loading {RERANKER_CONFIGS[rname]['model']} ({len(eval_items)} queries x up to {args.rerank_candidates} cands)...", flush=True)
        rr = Reranker(RERANKER_CONFIGS[rname])
        print(f"[Rerank:{rname}] Model loaded ({time.time() - t0:.1f}s); scoring...", flush=True)
        for idx_q, it in enumerate(eval_items, 1):
            qid, q = it["q_id"], it["question"]
            cand_cids = [cid for cid, _ in rrf_by_qid[qid][:args.rerank_candidates]]
            passages = [global_chunk_map[c]["title"] + "\n" + global_chunk_map[c]["text"] for c in cand_cids]
            scs = rr.score(q, passages, batch_size=args.rerank_batch_size) if passages else []
            rerank_scores[rname][qid] = dict(zip(cand_cids, scs))
            if idx_q % 50 == 0 or idx_q == len(eval_items):
                print(f"  [Rerank:{rname}] {idx_q}/{len(eval_items)} done ({time.time() - t0:.1f}s)", flush=True)
        timings[f"rerank_{rname}_s"] = round(time.time() - t0, 2)
        del rr
        free_gpu()
        print(f"[Rerank:{rname}] total={timings[f'rerank_{rname}_s']}s", flush=True)

    # 5. Method A: Local On-the-Fly Graph + PPR (zero corpus scan)
    t0 = time.time()
    print(f"[PPR-Local] Building local graphs & walking for {len(eval_items)} queries...", flush=True)
    ppr_local_rrf_by_qid = {}
    ppr_local_rerank_by_qid = {}
    primary_reranker = reranker_names[0] if reranker_names else None
    for idx_q, it in enumerate(eval_items, 1):
        qid, q = it["q_id"], it["question"]
        cand_cids = [cid for cid, _ in rrf_by_qid[qid][:args.rerank_candidates]]
        cands = [global_chunk_map[c] for c in cand_cids]
        rrf_seeds = dict(rrf_by_qid[qid][:args.rerank_candidates])
        ppr_local_rrf_by_qid[qid] = build_local_graph_and_ppr(q, cands, rrf_seeds, alpha=0.55, n_iter=15)
        if primary_reranker:
            r_map = minmax_normalize_map(rerank_scores[primary_reranker][qid])
            # Square positive normalized score to sharpen high-confidence seeds
            sharp_seed = {c: (r_map.get(c, 0.0) ** 2) + 1e-4 for c in cand_cids}
            ppr_local_rerank_by_qid[qid] = build_local_graph_and_ppr(q, cands, sharp_seed, alpha=0.55, n_iter=15)
        if idx_q % 300 == 0 or idx_q == len(eval_items):
            print(f"  [PPR-Local] {idx_q}/{len(eval_items)} done ({time.time() - t0:.1f}s)", flush=True)
    timings["ppr_local_graph_and_walk_s"] = round(time.time() - t0, 2)
    print(f"[PPR-Local] {len(eval_items)} queries in {timings['ppr_local_graph_and_walk_s']}s", flush=True)

    # 6. Method B: Runtime Corpus Title-Link Expansion + PPR (optional, zero pre-saved files)
    ppr_exp_by_qid = {}
    exp_rerank_by_qid = {}
    exp_counts = []
    if not args.skip_title_expansion:
        t0 = time.time()
        print(f"[TitleIndex] Scanning {len(chunk_store.chunk_files)} chunk files to build runtime title map...", flush=True)
        _, title_to_cids = chunk_store.scan_all_titles()
        matcher = FastTitleMatcher(title_to_cids, min_len=2, max_title_df=300)
        timings["runtime_title_index_build_s"] = round(time.time() - t0, 2)
        print(f"[TitleIndex] Built at runtime in {timings['runtime_title_index_build_s']}s ({len(matcher.title_idf)} titles)", flush=True)

        t1 = time.time()
        print(f"[PPR-Expanded] Expanding candidates & walking for {len(eval_items)} queries...", flush=True)
        exp_cands_map = {}
        for idx_q, it in enumerate(eval_items, 1):
            qid, q = it["q_id"], it["question"]
            base_cids = [cid for cid, _ in rrf_by_qid[qid][:args.rerank_candidates]]
            if primary_reranker:
                base_cids_for_seed = sorted(base_cids, key=lambda c: -rerank_scores[primary_reranker][qid].get(c, -1e9))
                seed_src = {c: (minmax_normalize_map(rerank_scores[primary_reranker][qid]).get(c, 0.0) ** 2) + 1e-4 for c in base_cids}
            else:
                base_cids_for_seed = base_cids
                seed_src = dict(rrf_by_qid[qid][:args.rerank_candidates])

            local_map = {c: global_chunk_map[c] for c in base_cids}
            exp_chunks, exp_seeds, n_new = expand_candidates_by_titles(
                q, base_cids_for_seed, local_map, seed_src, matcher, title_to_cids, chunk_store,
                top_m_seeds=15, max_cids_per_title=2, expand_budget=60,
            )
            exp_counts.append(n_new)
            for cobj in exp_chunks:
                global_chunk_map[int(cobj["chunk_id"])] = cobj
            exp_cands_map[qid] = [int(c["chunk_id"]) for c in exp_chunks]
            ppr_exp_by_qid[qid] = build_local_graph_and_ppr(q, exp_chunks, exp_seeds, alpha=0.55, n_iter=15)
            if idx_q % 300 == 0 or idx_q == len(eval_items):
                print(f"  [PPR-Expanded] {idx_q}/{len(eval_items)} done ({time.time() - t1:.1f}s)", flush=True)
        timings["ppr_expanded_graph_and_walk_s"] = round(time.time() - t1, 2)
        print(f"[PPR-Expanded] {len(eval_items)} queries in {timings['ppr_expanded_graph_and_walk_s']}s (avg new={np.mean(exp_counts):.1f})", flush=True)

        if args.rerank_expanded and primary_reranker:
            t2 = time.time()
            print(f"[Rerank-Expanded:{primary_reranker}] Loading model...", flush=True)
            rr = Reranker(RERANKER_CONFIGS[primary_reranker])
            for idx_q, it in enumerate(eval_items, 1):
                qid, q = it["q_id"], it["question"]
                base_map = rerank_scores[primary_reranker][qid]
                new_only = [c for c in exp_cands_map[qid] if c not in base_map]
                merged = dict(base_map)
                if new_only:
                    passages = [global_chunk_map[c]["title"] + "\n" + global_chunk_map[c]["text"] for c in new_only]
                    new_sc = rr.score(q, passages, batch_size=args.rerank_batch_size)
                    for c, sc in zip(new_only, new_sc):
                        merged[c] = sc
                exp_rerank_by_qid[qid] = merged
                if idx_q % 50 == 0 or idx_q == len(eval_items):
                    print(f"  [Rerank-Expanded:{primary_reranker}] {idx_q}/{len(eval_items)} done ({time.time() - t2:.1f}s)", flush=True)
            timings["ppr_expanded_rerank_s"] = round(time.time() - t2, 2)
            del rr
            free_gpu()

    # 7. Assemble ranked predictions for all methods
    predictions = {}
    for r in retrievers:
        predictions[f"ret_{r}"] = {
            it["q_id"]: [c for c, _ in search_results[r].get(it["question"], [])]
            for it in eval_items
        }
    predictions["rrf"] = {it["q_id"]: [c for c, _ in rrf_by_qid[it["q_id"]]] for it in eval_items}
    predictions["rrf+ppr_local"] = {}
    for it in eval_items:
        qid = it["q_id"]
        rrf_z = z_normalize_map(dict(rrf_by_qid[qid][:args.rerank_candidates]))
        ppr_z = z_normalize_map(ppr_local_rrf_by_qid[qid])
        blended = {c: 0.7 * rrf_z.get(c, 0.0) + 0.3 * ppr_z.get(c, 0.0) for c in rrf_z}
        predictions["rrf+ppr_local"][qid] = sorted(blended, key=lambda c: (-blended[c], c))

    for rname in reranker_names:
        predictions[f"rerank_{rname}"] = {
            it["q_id"]: sorted(rerank_scores[rname][it["q_id"]], key=lambda c: (-rerank_scores[rname][it["q_id"]][c], c))
            for it in eval_items
        }

    if primary_reranker:
        predictions[f"rerank_{primary_reranker}+title_cap2"] = {
            it["q_id"]: select_title_capped(predictions[f"rerank_{primary_reranker}"][it["q_id"]], global_chunk_map, max_per_title_top5=2, top_k=100)
            for it in eval_items
        }
        predictions[f"rerank_{primary_reranker}+mmr"] = {
            it["q_id"]: select_mmr_diversity(rerank_scores[primary_reranker][it["q_id"]], global_chunk_map, top_k=100, lam=0.35)
            for it in eval_items
        }
        predictions[f"rerank_{primary_reranker}+ppr_local"] = {}
        for it in eval_items:
            qid = it["q_id"]
            rz = z_normalize_map(rerank_scores[primary_reranker][qid])
            pz = z_normalize_map(ppr_local_rerank_by_qid[qid])
            blended = {c: 0.75 * rz.get(c, 0.0) + 0.25 * pz.get(c, 0.0) for c in rz}
            predictions[f"rerank_{primary_reranker}+ppr_local"][qid] = sorted(blended, key=lambda c: (-blended[c], c))

    if ppr_exp_by_qid:
        predictions["ppr_expanded_only"] = {
            it["q_id"]: sorted(ppr_exp_by_qid[it["q_id"]], key=lambda c: (-ppr_exp_by_qid[it["q_id"]][c], c))
            for it in eval_items
        }
        if primary_reranker:
            predictions[f"rerank_{primary_reranker}+ppr_expanded"] = {}
            for it in eval_items:
                qid = it["q_id"]
                src_map = exp_rerank_by_qid.get(qid) or rerank_scores[primary_reranker][qid]
                rz = z_normalize_map(src_map)
                pz = z_normalize_map(ppr_exp_by_qid[qid])
                cands = set(pz) | set(rz)
                blended = {c: 0.70 * rz.get(c, -2.0) + 0.30 * pz.get(c, 0.0) for c in cands}
                predictions[f"rerank_{primary_reranker}+ppr_expanded"][qid] = sorted(blended, key=lambda c: (-blended[c], c))
            predictions[f"rerank_{primary_reranker}+ppr_expanded+mmr"] = {
                it["q_id"]: select_mmr_diversity(
                    {
                        c: 0.70 * z_normalize_map(exp_rerank_by_qid.get(it["q_id"]) or rerank_scores[primary_reranker][it["q_id"]]).get(c, -2.0)
                        + 0.30 * z_normalize_map(ppr_exp_by_qid[it["q_id"]]).get(c, 0.0)
                        for c in set(ppr_exp_by_qid[it["q_id"]])
                    },
                    global_chunk_map, top_k=100, lam=0.35,
                )
                for it in eval_items
            }

    if len(reranker_names) >= 2:
        predictions["rerank_all_mean_z"] = {}
        for it in eval_items:
            qid = it["q_id"]
            z_maps = [z_normalize_map(rerank_scores[rn][qid]) for rn in reranker_names]
            cands = list(z_maps[0].keys())
            blended = {c: sum(zm.get(c, 0.0) for zm in z_maps) / len(z_maps) for c in cands}
            predictions["rerank_all_mean_z"][qid] = sorted(blended, key=lambda c: (-blended[c], c))

    # 8. Evaluate Recall@K
    metrics = compute_metrics_table(eval_items, predictions)
    summary_out = {
        "hardware_info": hw_info,
        "n_eval": len(eval_items),
        "retrievers": retrievers,
        "rerankers": reranker_names,
        "rerank_candidates": args.rerank_candidates,
        "timings_sec": timings,
        "avg_expanded_candidates": round(float(np.mean(exp_counts)), 2) if exp_counts else 0.0,
        "metrics": metrics,
    }
    summary_path = os.path.join(args.out_dir, "benchmark_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_out, f, ensure_ascii=False, indent=2)

    # 9. Export numeric-only candidate feature rows for LTR/CatBoost/LightGBM/DPP experiments
    feat_path = os.path.join(args.out_dir, "ltr_features.jsonl.gz")
    n_feat_rows = 0
    with gzip.open(feat_path, "wt", encoding="utf-8") as gz:
        for it in eval_items:
            qid, q = it["q_id"], it["question"]
            supp = set(it["supporting_chunk_ids"])
            prim = int(it["primary_chunk_id"])
            q_toks = safe_tokenize_for_graph(q)
            cand_cids = [cid for cid, _ in rrf_by_qid[qid][:args.rerank_candidates]]
            if qid in ppr_exp_by_qid:
                cand_cids = list(dict.fromkeys(cand_cids + list(ppr_exp_by_qid[qid].keys())))

            rrf_dict = dict(rrf_by_qid[qid])
            ppr_loc_norm = z_normalize_map(ppr_local_rerank_by_qid.get(qid) or ppr_local_rrf_by_qid.get(qid, {}))
            ppr_exp_norm = z_normalize_map(ppr_exp_by_qid.get(qid, {}))
            rerank_norm = {rn: z_normalize_map(rerank_scores[rn][qid]) for rn in reranker_names}

            # Within-title rank using primary score
            order_ref = sorted(
                cand_cids,
                key=lambda c: (
                    -(rerank_scores[primary_reranker][qid].get(c, -1e9) if primary_reranker else rrf_dict.get(c, 0.0)),
                    c,
                ),
            )
            title_seen = Counter()
            within_title_rank = {}
            total_title_cnt = Counter((global_chunk_map.get(c, {}).get("title") or "") for c in cand_cids)
            for c in order_ref:
                t = (global_chunk_map.get(c, {}).get("title") or "")
                title_seen[t] += 1
                within_title_rank[c] = title_seen[t]

            for cid in cand_cids:
                cobj = global_chunk_map.get(cid, {})
                title = (cobj.get("title") or "")
                text = (cobj.get("text") or "")
                c_toks = safe_tokenize_for_graph(title + " " + text)
                t_toks = safe_tokenize_for_graph(title)
                row = {
                    "q_id": qid,
                    "q_type": it["q_type"],
                    "chunk_id": cid,
                    "label_supporting": int(cid in supp),
                    "label_primary": int(cid == prim),
                    "rrf_score": round(rrf_dict.get(cid, 0.0), 6),
                    "hit_count": sum(1 for r in retrievers if cid in rank_maps[qid][r]),
                    "ppr_local_z": round(ppr_loc_norm.get(cid, -3.0), 5),
                    "ppr_exp_z": round(ppr_exp_norm.get(cid, -3.0), 5),
                    "same_title_count": int(total_title_cnt.get(title, 1)),
                    "within_title_rank": int(within_title_rank[cid]),
                    "title_in_query": int(bool(title and title in q)),
                    "q_tok_overlap": round(len(q_toks & c_toks) / max(1, len(q_toks)), 4),
                    "q_title_overlap": round(len(q_toks & t_toks) / max(1, len(q_toks)), 4),
                    "text_len": len(text),
                }
                for r in retrievers:
                    row[f"{r}_score"] = round(float(score_maps[qid][r].get(cid, 0.0)), 6)
                    row[f"{r}_rank"] = int(rank_maps[qid][r].get(cid, args.top_k_per_retriever + 50))
                for rn in reranker_names:
                    row[f"rerank_{rn}_raw"] = round(float(rerank_scores[rn][qid].get(cid, -99.0)), 6)
                    row[f"rerank_{rn}_z"] = round(float(rerank_norm[rn].get(cid, -3.0)), 5)
                gz.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_feat_rows += 1

    chunk_store.close()
    print(f"\n[Done] Saved summary: {summary_path}")
    print(f"[Done] Saved {n_feat_rows} LTR feature rows: {feat_path}")
    print("\n=== Timings (sec) ===")
    print(json.dumps(timings, ensure_ascii=False, indent=2))
    print("\n=== Key Overall & 2-Hop Both@5 / Both@10 / Both@100 ===")
    for m, mres in metrics.items():
        ov = mres.get("overall", {})
        h2 = mres.get("all_2hop", {})
        s1 = mres.get("single_hop", {})
        print(
            f"  {m:34s} | 1hop@5={s1.get('both@5', 0):.3f} | "
            f"2hop both@5={h2.get('both@5', 0):.3f} both@10={h2.get('both@10', 0):.3f} both@100={h2.get('both@100', 0):.3f} | "
            f"all primary@5={ov.get('primary@5', 0):.3f}"
        )


if __name__ == "__main__":
    main()
