"""
train_p2_reranker.py
================================================================================
Phase 6-P2: `cl-nagoya/ruri-v3-reranker-310m` を InfoNCE + MarginMSE 複合損失で
マルチホップ検索（Pass-1 & Pass-2）に適応学習（BF16 フルファインチューニング）する。

特徴:
  - Listwise InfoNCE + 2者強教師 (0.55*Ruri + 0.45*BGE) ベースの Pairwise MarginMSE
  - 推論時はそのまま `AutoModelForSequenceClassification` としてロードでき、
    T4 本番推論時間の増加ゼロ (+0秒) で既存 Ruri リランカーと差し替え可能
  - Validation の Top-1 正解率 (val_top1_acc) / MRR / Loss を定期評価してベスト保存

※ Competition Rule 6.2 遵守のため、個別の質問・本文テキストは出力しません。
================================================================================
"""

import argparse
import csv
import json
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


BASE_RERANKER_ID = "cl-nagoya/ruri-v3-reranker-310m"
BASE_RERANKER_REV = "2c23c61a90583f0348880a2ffb2d7fd29e2d14f1"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_groups(path: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
            if max_samples and len(rows) >= max_samples:
                break
    return rows


class RerankerGroupDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], max_negatives: int = 11, is_train: bool = True) -> None:
        self.rows = rows
        self.max_negatives = max_negatives
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.rows[idx]
        negs = list(r["negatives"])
        if self.is_train and len(negs) > self.max_negatives:
            negs = random.sample(negs, self.max_negatives)
        else:
            negs = negs[:self.max_negatives]
        return {
            "query": r["query"],
            "pos_text": r["pos_text"],
            "pos_teacher_z": float(r.get("pos_teacher_z", 0.0)),
            "neg_texts": [n["text"] for n in negs],
            "neg_teacher_zs": [float(n.get("teacher_z", 0.0)) for n in negs],
        }


def collate_reranker_groups(
    batch: List[Dict[str, Any]],
    tokenizer: Any,
    max_length: int = 512,
    max_negatives: int = 11,
) -> Dict[str, Any]:
    bsz = len(batch)
    width = 1 + max_negatives
    flat_q: List[str] = []
    flat_p: List[str] = []
    valid_mask = torch.zeros((bsz, width), dtype=torch.bool)
    teacher_zs = torch.zeros((bsz, width), dtype=torch.float32)

    for i, item in enumerate(batch):
        q = item["query"]
        flat_q.append(q)
        flat_p.append(item["pos_text"])
        valid_mask[i, 0] = True
        teacher_zs[i, 0] = item["pos_teacher_z"]

        negs = item["neg_texts"][:max_negatives]
        neg_zs = item["neg_teacher_zs"][:max_negatives]
        for j in range(max_negatives):
            if j < len(negs):
                flat_q.append(q)
                flat_p.append(negs[j])
                valid_mask[i, 1 + j] = True
                teacher_zs[i, 1 + j] = neg_zs[j]
            else:
                # ダミーパディング（loss計算時は valid_mask で除外）
                flat_q.append(q)
                flat_p.append(item["pos_text"])

    enc = tokenizer(
        flat_q,
        flat_p,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return {
        "enc": enc,
        "valid_mask": valid_mask,
        "teacher_zs": teacher_zs,
        "batch_size": bsz,
        "width": width,
    }


def compute_compound_loss(
    logits: torch.Tensor,
    valid_mask: torch.Tensor,
    teacher_zs: torch.Tensor,
    batch_size: int,
    width: int,
    *,
    temperature: float = 1.0,
    alpha_mse: float = 0.5,
    teacher_scale: float = 2.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Listwise InfoNCE Loss + Pairwise MarginMSE Loss を算出する。
    """
    raw_scores = logits[:, 0] if logits.shape[-1] == 1 else logits[:, -1]
    scores = raw_scores.float().view(batch_size, width)

    # InfoNCE (無効スロットは -1e4 でマスク)
    masked_scores = scores.masked_fill(~valid_mask, -1e4)
    targets = torch.zeros(batch_size, dtype=torch.long, device=scores.device)
    loss_infonce = F.cross_entropy(masked_scores / max(temperature, 1e-4), targets)

    # MarginMSE: (s_pos - s_neg) vs teacher_scale * (t_pos - t_neg)
    neg_mask = valid_mask[:, 1:]
    pred_margin = scores[:, 0:1] - scores[:, 1:]
    teacher_margin = teacher_scale * (teacher_zs[:, 0:1] - teacher_zs[:, 1:])
    if neg_mask.any():
        diff_sq = ((pred_margin - teacher_margin) ** 2) * neg_mask.float()
        loss_mse = diff_sq.sum() / neg_mask.float().sum().clamp(min=1.0)
    else:
        loss_mse = torch.zeros((), device=scores.device, dtype=torch.float32)

    total_loss = loss_infonce + alpha_mse * loss_mse
    return total_loss, loss_infonce, loss_mse


@torch.inference_mode()
def evaluate_validation(
    model: nn.Module,
    val_rows: List[Dict[str, Any]],
    tokenizer: Any,
    device: torch.device,
    *,
    batch_size: int,
    max_length: int,
    max_negatives: int,
    temperature: float,
    alpha_mse: float,
    teacher_scale: float,
) -> Dict[str, float]:
    model.eval()
    ds = RerankerGroupDataset(val_rows, max_negatives=max_negatives, is_train=False)
    total_loss = 0.0
    total_infonce = 0.0
    total_mse = 0.0
    n_groups = 0
    top1_hits = 0
    mrr_sum = 0.0

    for start in range(0, len(ds), batch_size):
        batch_items = [ds[i] for i in range(start, min(start + batch_size, len(ds)))]
        collated = collate_reranker_groups(batch_items, tokenizer, max_length=max_length, max_negatives=max_negatives)
        enc = {k: v.to(device) for k, v in collated["enc"].items()}
        valid_mask = collated["valid_mask"].to(device)
        teacher_zs = collated["teacher_zs"].to(device)
        bsz = collated["batch_size"]
        width = collated["width"]

        out = model(**enc)
        loss, l_nce, l_mse = compute_compound_loss(
            out.logits, valid_mask, teacher_zs, bsz, width,
            temperature=temperature, alpha_mse=alpha_mse, teacher_scale=teacher_scale,
        )

        raw_scores = out.logits[:, 0] if out.logits.shape[-1] == 1 else out.logits[:, -1]
        scores = raw_scores.float().view(bsz, width).masked_fill(~valid_mask, -1e9)
        pos_scores = scores[:, 0:1]
        # pos_score より厳密に高い負例数 + 1 = 順位
        ranks = (scores[:, 1:] >= pos_scores).sum(dim=1) + 1
        top1_hits += int((ranks == 1).sum().item())
        mrr_sum += float((1.0 / ranks.float()).sum().item())

        total_loss += float(loss.item()) * bsz
        total_infonce += float(l_nce.item()) * bsz
        total_mse += float(l_mse.item()) * bsz
        n_groups += bsz

    model.train()
    denom = max(n_groups, 1)
    return {
        "val_loss": round(total_loss / denom, 5),
        "val_infonce": round(total_infonce / denom, 5),
        "val_mse": round(total_mse / denom, 5),
        "val_top1_acc": round(top1_hits / denom, 5),
        "val_mrr": round(mrr_sum / denom, 5),
        "val_groups": n_groups,
    }


def run_self_test() -> None:
    print("=================================================================")
    print(" 🧪 【セルフテスト開始】 P2 Reranker 複合損失 (InfoNCE + MarginMSE)")
    print("=================================================================")
    torch.manual_seed(42)

    class _DummyReranker(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(64, 16)
            self.head = nn.Linear(16, 1)

        def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> Any:
            h = self.emb(input_ids).mean(dim=1)
            logits = self.head(h)
            return type("Out", (), {"logits": logits})()

    model = _DummyReranker()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    bsz, width, seq_len = 4, 5, 8
    input_ids = torch.randint(0, 64, (bsz * width, seq_len))
    valid_mask = torch.ones((bsz, width), dtype=torch.bool)
    valid_mask[0, -1] = False
    teacher_zs = torch.tensor([
        [2.0, 0.5, -0.5, -1.0, 0.0],
        [1.8, 0.2, -0.3, -1.2, -1.5],
        [2.5, 1.0, 0.1, -0.8, -1.1],
        [1.5, 0.0, -0.4, -0.9, -1.3],
    ], dtype=torch.float32)

    out0 = model(input_ids)
    loss0, nce0, mse0 = compute_compound_loss(out0.logits, valid_mask, teacher_zs, bsz, width)
    loss0.backward()
    opt.step()
    opt.zero_grad()

    assert torch.isfinite(loss0) and torch.isfinite(nce0) and torch.isfinite(mse0)
    print(f"[PASS] InfoNCE + MarginMSE 順伝播・勾配更新正常 (loss={loss0.item():.4f}, nce={nce0.item():.4f}, mse={mse0.item():.4f})")
    print("=================================================================")
    print(" 🎉 P2 Reranker 学習スクリプト セルフテスト合格！")
    print("=================================================================")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6-P2: Train Ruri-v3-reranker-310m (BF16 InfoNCE + MarginMSE)")
    parser.add_argument("--train_file", type=str, default=None, help="p2_reranker_train.jsonl")
    parser.add_argument("--val_file", type=str, default=None, help="p2_reranker_val.jsonl")
    parser.add_argument("--output_dir", type=str, default="p2_reranker_model", help="学習済みモデル保存先")
    parser.add_argument("--epochs", type=float, default=2.0, help="学習エポック数 (デフォルト: 2.0)")
    parser.add_argument("--batch_size", type=int, default=8, help="1ステップあたりグループ数 (各グループ12ペア -> 96ペア)")
    parser.add_argument("--grad_accum", type=int, default=2, help="勾配累積ステップ数")
    parser.add_argument("--lr", type=float, default=2e-5, help="学習率 (デフォルト: 2e-5)")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_negatives", type=int, default=11)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--alpha_mse", type=float, default=0.5, help="MarginMSE 損失の重み")
    parser.add_argument("--teacher_scale", type=float, default=2.0, help="Z-score 教師差分のスケーリング係数")
    parser.add_argument("--eval_steps", type=int, default=250, help="Validation 評価間隔 (optimizer step 単位)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.train_file or not os.path.exists(args.train_file):
        raise FileNotFoundError(f"--train_file が見つかりません: {args.train_file}")
    if not args.val_file or not os.path.exists(args.val_file):
        raise FileNotFoundError(f"--val_file が見つかりません: {args.val_file}")

    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    best_dir = os.path.join(args.output_dir, "best_ruri_reranker")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)

    print(f"[*] Loading {BASE_RERANKER_ID} (rev={BASE_RERANKER_REV}, dtype={dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_RERANKER_ID, revision=BASE_RERANKER_REV)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_RERANKER_ID, revision=BASE_RERANKER_REV, torch_dtype=dtype
    ).to(device)

    train_rows = load_groups(args.train_file)
    val_rows = load_groups(args.val_file)
    print(f"[*] Loaded train={len(train_rows):,} groups, val={len(val_rows):,} groups", flush=True)

    # Baseline (学習前) 評価
    init_val = evaluate_validation(
        model, val_rows, tokenizer, device,
        batch_size=args.batch_size, max_length=args.max_length, max_negatives=args.max_negatives,
        temperature=args.temperature, alpha_mse=args.alpha_mse, teacher_scale=args.teacher_scale,
    )
    print(f"[Init Val] {init_val}", flush=True)

    train_ds = RerankerGroupDataset(train_rows, max_negatives=args.max_negatives, is_train=True)
    steps_per_epoch = math.ceil(len(train_ds) / args.batch_size)
    total_micro_steps = int(math.ceil(steps_per_epoch * args.epochs))
    total_opt_steps = max(1, total_micro_steps // args.grad_accum)
    warmup_steps = max(1, int(total_opt_steps * 0.1))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)

    best_score = (init_val["val_top1_acc"], init_val["val_mrr"], -init_val["val_loss"])
    model.save_pretrained(best_dir)
    tokenizer.save_pretrained(best_dir)

    history: List[Dict[str, Any]] = [{"step": 0, **init_val}]
    best_metrics = {"step": 0, **init_val}

    model.train()
    optimizer.zero_grad()
    global_micro = 0
    global_step = 0
    running_loss = 0.0
    running_cnt = 0
    t0 = time.time()

    indices = list(range(len(train_ds)))
    ep_idx = 0
    while global_micro < total_micro_steps:
        ep_idx += 1
        random.shuffle(indices)
        for s in range(0, len(indices), args.batch_size):
            if global_micro >= total_micro_steps:
                break
            batch_idxs = indices[s : s + args.batch_size]
            batch_items = [train_ds[i] for i in batch_idxs]
            collated = collate_reranker_groups(
                batch_items, tokenizer, max_length=args.max_length, max_negatives=args.max_negatives
            )
            enc = {k: v.to(device) for k, v in collated["enc"].items()}
            valid_mask = collated["valid_mask"].to(device)
            teacher_zs = collated["teacher_zs"].to(device)

            out = model(**enc)
            loss, _, _ = compute_compound_loss(
                out.logits, valid_mask, teacher_zs, collated["batch_size"], collated["width"],
                temperature=args.temperature, alpha_mse=args.alpha_mse, teacher_scale=args.teacher_scale,
            )
            (loss / args.grad_accum).backward()
            running_loss += float(loss.item())
            running_cnt += 1
            global_micro += 1

            if global_micro % args.grad_accum == 0 or global_micro == total_micro_steps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 50 == 0:
                    avg_l = running_loss / max(running_cnt, 1)
                    print(
                        f"  [Train ep={ep_idx}] step={global_step}/{total_opt_steps} | loss={avg_l:.4f} | elapsed={time.time() - t0:.1f}s",
                        flush=True,
                    )
                    running_loss, running_cnt = 0.0, 0

                if (global_step % args.eval_steps == 0) or (global_micro == total_micro_steps):
                    val_m = evaluate_validation(
                        model, val_rows, tokenizer, device,
                        batch_size=args.batch_size, max_length=args.max_length, max_negatives=args.max_negatives,
                        temperature=args.temperature, alpha_mse=args.alpha_mse, teacher_scale=args.teacher_scale,
                    )
                    score_tuple = (val_m["val_top1_acc"], val_m["val_mrr"], -val_m["val_loss"])
                    is_best = score_tuple > best_score
                    if is_best:
                        best_score = score_tuple
                        best_metrics = {"step": global_step, **val_m}
                        model.save_pretrained(best_dir)
                        tokenizer.save_pretrained(best_dir)
                    history.append({"step": global_step, **val_m})
                    print(
                        f"  [Eval step={global_step}] top1={val_m['val_top1_acc']:.4f} | mrr={val_m['val_mrr']:.4f} | loss={val_m['val_loss']:.4f}"
                        + (" ★ BEST" if is_best else ""),
                        flush=True,
                    )

    csv_path = os.path.join(args.output_dir, "training_history.csv")
    if history:
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    summary = {
        "base_model": BASE_RERANKER_ID,
        "base_revision": BASE_RERANKER_REV,
        "train_groups": len(train_rows),
        "val_groups": len(val_rows),
        "total_opt_steps": total_opt_steps,
        "init_val": init_val,
        "best_val": best_metrics,
        "best_model_dir": best_dir,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(args.output_dir, "p2_train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[*] 学習済み Ruri Reranker 保存先: {best_dir}")


if __name__ == "__main__":
    main()
