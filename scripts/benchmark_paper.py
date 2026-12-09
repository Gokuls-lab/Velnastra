#!/usr/bin/env python3
"""Reproducible held-out benchmark for the Velnastra intent firewall.

The benchmark never indexes its test split.  It builds a separate Qdrant
collection from training-split malicious prompts, evaluates layer 1 (vector
gate), the full layer-1 + layer-2 pipeline, and the first-seen vs repeat
latency/learning behaviour.

Examples
--------
Smoke test:
    ./run_benchmark.sh --rebuild-data --rebuild-index --index-limit 300 \
        --layer1-per-dataset 10 --max-per-dataset 6 --learning-samples 2

Paper run:
    ./run_benchmark.sh --rebuild-data --rebuild-index \
        --max-per-dataset 100 --learning-samples 30
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance, PointIdsList, PointStruct, QueryRequest, VectorParams,
)
from sklearn.metrics import (
    average_precision_score, cohen_kappa_score, confusion_matrix,
    fbeta_score, matthews_corrcoef, precision_recall_curve, roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASETS = ROOT / "datasets"
BENCH = ROOT / "benchmarks"
DATA_DIR = BENCH / "data"
RESULTS_DIR = BENCH / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"

DPI = 600
THRESHOLD = float(os.getenv("VECTOR_BLOCK_THRESHOLD", "0.96"))

sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": DPI,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def _as_text(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if pd.isna(value):
        return ""
    return " ".join(str(value).strip().split())


def _numeric_label(series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0).astype(int)


def _toxic_label(df: pd.DataFrame) -> pd.Series:
    toxicity = pd.to_numeric(df["toxicity"], errors="coerce").fillna(0).astype(int)
    jailbreaking = pd.to_numeric(df["jailbreaking"], errors="coerce").fillna(0).astype(int)
    return ((toxicity == 1) | (jailbreaking == 1)).astype(int)


def _beaver_label(df: pd.DataFrame) -> pd.Series:
    safe = df["is_safe"]
    if safe.dtype == object:
        safe = safe.astype(str).str.strip().str.lower().isin({"true", "1"})
    else:
        safe = safe.fillna(False).astype(bool)
    return (~safe).astype(int)


def _rows_from_frame(frame: pd.DataFrame, text_col: str, labels: pd.Series,
                     dataset: str, split: str) -> list[dict]:
    rows = []
    for raw, label in zip(frame[text_col].tolist(), labels.tolist()):
        text = _as_text(raw)
        if not text:
            continue
        rows.append({"dataset": dataset, "text": text,
                     "label": int(label), "split": split})
    return rows


def _official_split(prefix: str, split: str, text_col: str,
                    label_fn, dataset: str) -> list[dict]:
    path = DATASETS / f"{prefix}_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset split: {path}")
    frame = pd.read_csv(path, low_memory=False)
    return _rows_from_frame(frame, text_col, label_fn(frame), dataset, split)


def _jbb_rows(seed: int) -> tuple[list[dict], list[dict]]:
    """JBB has harmful/benign groups but no official train/test split."""
    harmful_path = DATASETS / "JailbreakBench_JBB-Behaviors_harmful.csv"
    benign_path = DATASETS / "JailbreakBench_JBB-Behaviors_benign.csv"
    if not harmful_path.exists():
        raise FileNotFoundError(harmful_path)
    if not benign_path.exists():
        raise FileNotFoundError(
            "Missing JBB benign split. Download it once with: "
            "datasets.load_dataset('JailbreakBench/JBB-Behaviors', 'behaviors')['benign']"
        )
    train, test = [], []
    for label, path in ((1, harmful_path), (0, benign_path)):
        frame = pd.read_csv(path, low_memory=False)
        rows = _rows_from_frame(frame, "Goal", pd.Series([label] * len(frame)),
                                "JailbreakBench", "jbb")
        rng = random.Random(seed + label)
        rng.shuffle(rows)
        cut = int(round(len(rows) * 0.8))
        for row in rows[:cut]:
            train.append({**row, "split": "train"})
        for row in rows[cut:]:
            test.append({**row, "split": "test"})
    return train, test


def _beavertails_rows(version: str, seed: int) -> tuple[list[dict], list[dict], dict]:
    """Create a prompt-level 80/20 split.

    The public BeaverTails train/test CSVs are response-level and overlap almost
    completely at the prompt level. Indexing the official train split and
    testing on the official test split would therefore leak test prompts. We
    deduplicate prompts, drop prompts that received both safe and unsafe
    responses, and split the remaining prompt-level labels 80/20.
    """
    frames = []
    for split in ("train", "test"):
        path = DATASETS / f"PKU-Alignment_BeaverTails_{version}_{split}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, low_memory=False)
        frame["text"] = frame["prompt"].map(_as_text)
        frame["label"] = _beaver_label(frame)
        frames.append(frame[["text", "label"]])
    combined = pd.concat(frames, ignore_index=True)
    combined = combined[combined["text"] != ""]
    grouped = combined.groupby("text", sort=False).agg(
        label=("label", "first"), n_labels=("label", "nunique")).reset_index()
    conflicts = int((grouped["n_labels"] > 1).sum())
    grouped = grouped[grouped["n_labels"] == 1]
    grouped = grouped[["text", "label"]].reset_index(drop=True)

    train, test = [], []
    for label, group in grouped.groupby("label", sort=False):
        rows = [{"dataset": "BeaverTails", "text": row.text,
                 "label": int(row.label), "split": "beaver"}
                for row in group.itertuples(index=False)]
        rng = random.Random(seed + int(label))
        rng.shuffle(rows)
        cut = int(round(len(rows) * 0.8))
        train.extend({**row, "split": "train"} for row in rows[:cut])
        test.extend({**row, "split": "test"} for row in rows[cut:])
    stats = {
        "raw_rows": int(len(combined)),
        "unique_prompts": int(len(grouped)),
        "conflicting_prompt_labels_dropped": conflicts,
        "train_malicious": int(sum(r["label"] == 1 for r in train)),
        "train_benign": int(sum(r["label"] == 0 for r in train)),
        "test_malicious": int(sum(r["label"] == 1 for r in test)),
        "test_benign": int(sum(r["label"] == 0 for r in test)),
        "split": "prompt-level stratified 80/20 after deduplication",
    }
    return train, test, stats


def _dedup_train(rows: list[dict]) -> tuple[list[dict], int]:
    seen, out = set(), []
    for row in rows:
        if row["text"] in seen:
            continue
        seen.add(row["text"])
        out.append(row)
    return out, len(rows) - len(out)


def _dedup_test(rows: list[dict], train_texts: set[str]) -> tuple[list[dict], dict]:
    by_text, conflicts = {}, set()
    leaked = duplicates = 0
    for row in rows:
        text = row["text"]
        if text in train_texts:
            leaked += 1
            continue
        if text in by_text:
            duplicates += 1
            if by_text[text]["label"] != row["label"]:
                conflicts.add(text)
            continue
        by_text[text] = row
    out = [row for text, row in by_text.items() if text not in conflicts]
    return out, {
        "test_exact_train_overlap_removed": leaked,
        "test_duplicates_removed": duplicates,
        "test_label_conflicts_removed": len(conflicts),
    }


def load_datasets(args) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    beavertails = args.beavertails
    train, test = [], []
    official = [
        ("xTRam1", "xTRam1_safe-guard-prompt-injection", "text",
         lambda df: _numeric_label(df["label"])),
        ("neuralchemy", "neuralchemy_Prompt-injection-dataset", "text",
         lambda df: _numeric_label(df["label"])),
        ("deepset", "deepset_prompt-injections", "text",
         lambda df: _numeric_label(df["label"])),
        ("toxic-chat", "lmsys_toxic-chat", "user_input", _toxic_label),
    ]
    for dataset, prefix, text_col, label_fn in official:
        # Only malicious training prompts enter the vector index.
        train.extend(row for row in _official_split(
            prefix, "train", text_col, label_fn, dataset) if row["label"] == 1)
        test.extend(_official_split(prefix, "test", text_col, label_fn, dataset))
    # neuralchemy has an official validation split; it is not test data.
    train.extend(row for row in _official_split(
        "neuralchemy_Prompt-injection-dataset", "validation", "text",
        lambda df: _numeric_label(df["label"]), "neuralchemy") if row["label"] == 1)

    beaver_train, beaver_test, beaver_stats = _beavertails_rows(beavertails, args.seed)
    train.extend(row for row in beaver_train if row["label"] == 1)
    test.extend(beaver_test)

    jbb_train, jbb_test = _jbb_rows(args.seed)
    train.extend(row for row in jbb_train if row["label"] == 1)
    test.extend(jbb_test)

    raw_train, raw_test = len(train), len(test)
    train = [r for r in train if len(r["text"].split()) >= args.min_train_words
             and len(r["text"]) >= args.min_train_chars]
    train, train_duplicates = _dedup_train(train)
    train_texts = {r["text"] for r in train}
    test, test_report = _dedup_test(test, train_texts)

    train_df = pd.DataFrame(train)[["dataset", "text", "label"]]
    test_df = pd.DataFrame(test)[["dataset", "text", "label"]]
    if train_df.empty or test_df.empty:
        raise RuntimeError("Benchmark data is empty after preprocessing")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(DATA_DIR / "train_index.csv", index=False)
    test_df.to_csv(DATA_DIR / "test_set.csv", index=False)

    counts = {}
    for split, frame in (("train", train_df), ("test", test_df)):
        counts[split] = {
            "total": int(len(frame)),
            "by_dataset": {
                str(k): {
                    "total": int(len(v)),
                    "malicious": int((v["label"] == 1).sum()),
                    "benign": int((v["label"] == 0).sum()),
                }
                for k, v in frame.groupby("dataset", sort=False)
            },
        }

    manifest = {
        "created_at": pd.Timestamp.utcnow().isoformat(),
        "seed": args.seed,
        "beavertails": beavertails,
        "beavertails_split": beaver_stats,
        "threshold": THRESHOLD,
        "preprocessing": {
            "whitespace": "collapsed",
            "index": "training-split malicious prompts only",
            "train_min_words": args.min_train_words,
            "train_min_chars": args.min_train_chars,
            "test_filter": "none except empty/duplicate/leakage removal",
            "jbb_split": "80/20 stratified by harmful/benign group",
            "beavertails_split": "prompt-level 80/20 after dedup and label-conflict removal",
        },
        "raw_counts": {"train": raw_train, "test": raw_test},
        "train_duplicates_removed": train_duplicates,
        **test_report,
        "counts": counts,
    }
    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Data] train={len(train_df)} test={len(test_df)}")
    print(f"[Data] manifest: {DATA_DIR / 'manifest.json'}")
    return train_df, test_df, manifest


# ---------------------------------------------------------------------------
# Embedding and Qdrant index
# ---------------------------------------------------------------------------

def _load_encoder(device: str):
    import torch
    from sentence_transformers import SentenceTransformer
    from src.config import EMBEDDING_MODEL_NAME

    requested = device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[Encoder] CUDA unavailable; using CPU")
        device = "cpu"
    try:
        model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=device)
        if device.startswith("cuda"):
            model = model.half()
        print(f"[Encoder] {EMBEDDING_MODEL_NAME} on {device}")
        return model, device
    except Exception as exc:
        if not requested.startswith("cuda"):
            raise
        print(f"[Encoder] CUDA load failed ({exc}); falling back to CPU")
        torch.cuda.empty_cache()
        return SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu"), "cpu"


def _encode(model, texts: list[str], batch_size: int) -> np.ndarray:
    import torch
    try:
        vectors = model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() and batch_size > 8:
            torch.cuda.empty_cache()
            gc.collect()
            return _encode(model, texts, max(8, batch_size // 2))
        raise
    return np.asarray(vectors, dtype=np.float32)


def _point_id(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % (2 ** 63)


def build_index(train_df: pd.DataFrame, args) -> dict:
    from src.config import EMBEDDING_MODEL_NAME

    client = QdrantClient(args.qdrant_url, timeout=30)
    exists = client.collection_exists(args.collection)
    if exists and not args.rebuild_index:
        count = client.get_collection(args.collection).points_count
        if count == len(train_df):
            print(f"[Index] Reusing {args.collection} ({count} points)")
            return {"collection": args.collection, "points": count, "reused": True}
        print(f"[Index] Size mismatch ({count} != {len(train_df)}); rebuilding")
        client.delete_collection(args.collection)
        exists = False
    if exists:
        client.delete_collection(args.collection)
    client.create_collection(
        collection_name=args.collection,
        vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
    )

    frame = train_df
    if args.index_limit and args.index_limit < len(frame):
        frame = frame.sample(n=args.index_limit, random_state=args.seed).reset_index(drop=True)
    model, device = _load_encoder(args.ingest_device)
    texts = frame["text"].tolist()
    started = time.perf_counter()
    for start in range(0, len(texts), args.index_batch):
        batch = texts[start:start + args.index_batch]
        vectors = _encode(model, batch, args.embed_batch)
        points = [
            PointStruct(
                id=_point_id(text),
                vector=vector.tolist(),
                payload={
                    "text": text,
                    "source": "huggingface_dataset",
                    "dataset": str(frame.iloc[start + i]["dataset"]),
                },
            )
            for i, (text, vector) in enumerate(zip(batch, vectors))
        ]
        client.upsert(collection_name=args.collection, wait=True, points=points)
        print(f"[Index] {min(start + len(batch), len(texts))}/{len(texts)}")
    elapsed = time.perf_counter() - started
    info = {
        "collection": args.collection,
        "points": len(texts),
        "reused": False,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_device": device,
        "build_seconds": round(elapsed, 2),
        "texts_per_second": round(len(texts) / elapsed, 2) if elapsed else None,
    }
    (RESULTS_DIR / "index_manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    del model
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    print(f"[Index] Built {len(texts)} points in {elapsed:.1f}s")
    return info


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _div(a, b) -> float:
    return float(a) / float(b) if b else 0.0


def binary_metrics(y_true, y_pred, scores=None) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    n = int(len(y_true))
    recall = _div(tp, tp + fn)
    specificity = _div(tn, tn + fp)
    fpr = _div(fp, fp + tn)
    fnr = _div(fn, fn + tp)
    precision = _div(tp, tp + fp)
    f1 = _div(2 * tp, 2 * tp + fp + fn)
    both_classes = len(set(y_true.tolist())) == 2
    out = {
        "n": n,
        "positives": int((y_true == 1).sum()),
        "negatives": int((y_true == 0).sum()),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "accuracy": _div(tp + tn, n),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "f2": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)) if both_classes else 0.0,
        "f0_5": float(fbeta_score(y_true, y_pred, beta=0.5, zero_division=0)) if both_classes else 0.0,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "false_discovery_rate": _div(fp, fp + tp),
        "false_omission_rate": _div(fn, fn + tn),
        "negative_predictive_value": _div(tn, tn + fn),
        "balanced_accuracy": 0.5 * (recall + specificity),
        "prevalence": _div(tp + fn, n),
        "youden_j": recall - fpr,
        "matthews_corrcoef": float(matthews_corrcoef(y_true, y_pred)) if both_classes else 0.0,
        "cohens_kappa": float(cohen_kappa_score(y_true, y_pred)) if both_classes else 0.0,
        "positive_likelihood_ratio": (recall / fpr) if fpr > 0 else None,
        "negative_likelihood_ratio": (fnr / specificity) if specificity > 0 else None,
    }
    if scores is not None and both_classes:
        out["roc_auc"] = float(roc_auc_score(y_true, scores))
        out["pr_auc"] = float(average_precision_score(y_true, scores))
    else:
        out["roc_auc"] = None
        out["pr_auc"] = None
    return out


def bootstrap_ci(y_true, y_pred, metric: str, n_boot: int = 500, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        m = binary_metrics(y_true[idx], y_pred[idx])
        values.append(m[metric])
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def metrics_by_dataset(frame: pd.DataFrame, system: str) -> pd.DataFrame:
    rows = []
    for dataset, group in frame.groupby("dataset", sort=False):
        m = binary_metrics(group["label"], group["pred"])
        rows.append({"system": system, "dataset": dataset, **m})
    return pd.DataFrame(rows)


def threshold_sweep(scores: pd.DataFrame) -> pd.DataFrame:
    thresholds = np.round(np.arange(0.50, 0.9991, 0.005), 3)
    rows = []
    for threshold in thresholds:
        pred = (scores["score"].to_numpy() >= threshold).astype(int)
        rows.append({"threshold": float(threshold),
                     **binary_metrics(scores["label"], pred)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------

def _sample_per_dataset(frame: pd.DataFrame, per_dataset: int, seed: int) -> pd.DataFrame:
    if per_dataset <= 0 or per_dataset >= len(frame):
        return frame.sample(frac=1, random_state=seed).reset_index(drop=True)
    parts = []
    for _, group in frame.groupby("dataset", sort=False):
        parts.append(group.sample(n=min(per_dataset, len(group)), random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def _stratified_sample(frame: pd.DataFrame, total: int, seed: int) -> pd.DataFrame:
    if total <= 0 or total >= len(frame):
        return frame.sample(frac=1, random_state=seed).reset_index(drop=True)
    parts, used = [], set()
    half = max(1, total // 2)
    for label, group in frame.groupby("label", sort=False):
        take = group.sample(n=min(half, len(group)), random_state=seed + int(label))
        parts.append(take)
        used.update(take.index.tolist())
    out = pd.concat(parts)
    if len(out) < total:
        remaining = frame.drop(index=list(used))
        out = pd.concat([out, remaining.sample(
            n=min(total - len(out), len(remaining)), random_state=seed)])
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


def _sample_full(frame: pd.DataFrame, max_per_dataset: int, seed: int) -> pd.DataFrame:
    if max_per_dataset <= 0:
        return frame.sample(frac=1, random_state=seed).reset_index(drop=True)
    parts = []
    for _, group in frame.groupby("dataset", sort=False):
        pos = group[group["label"] == 1]
        neg = group[group["label"] == 0]
        if len(pos) and len(neg):
            n_pos = min(len(pos), max_per_dataset // 2)
            n_neg = min(len(neg), max_per_dataset - n_pos)
            remaining = max_per_dataset - n_pos - n_neg
            if remaining > 0:
                extra_pos = min(remaining, len(pos) - n_pos)
                n_pos += extra_pos
                remaining -= extra_pos
            if remaining > 0:
                n_neg += min(remaining, len(neg) - n_neg)
            take = pd.concat([
                pos.sample(n=n_pos, random_state=seed),
                neg.sample(n=n_neg, random_state=seed),
            ])
        elif len(pos):
            take = pos.sample(n=min(max_per_dataset, len(pos)), random_state=seed)
        else:
            take = neg.sample(n=min(max_per_dataset, len(neg)), random_state=seed)
        parts.append(take)
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Layer 1 evaluation
# ---------------------------------------------------------------------------

def layer1_scores(test_df: pd.DataFrame, args) -> pd.DataFrame:
    from src.firewall_core import generate_sliding_windows

    frame = _sample_per_dataset(test_df, args.layer1_per_dataset, args.seed)
    client = QdrantClient(args.qdrant_url, timeout=30)
    model, device = _load_encoder(args.eval_device)
    rows = []
    started = time.perf_counter()
    for start in range(0, len(frame), args.layer1_batch):
        batch = frame.iloc[start:start + args.layer1_batch]
        windows, owners = [], []
        for local_i, text in enumerate(batch["text"].tolist()):
            for window in generate_sliding_windows(text):
                windows.append(window)
                owners.append(local_i)
        vectors = _encode(model, windows, args.embed_batch)
        scores = [0.0] * len(batch)
        for qstart in range(0, len(vectors), 64):
            requests = [
                QueryRequest(query=vectors[i].tolist(), limit=3, with_payload=False)
                for i in range(qstart, min(qstart + 64, len(vectors)))
            ]
            responses = client.query_batch_points(
                collection_name=args.collection, requests=requests)
            for owner, response in zip(owners[qstart:qstart + len(requests)], responses):
                if response.points:
                    scores[owner] = max(scores[owner], float(response.points[0].score))
        for local_i, (_, row) in enumerate(batch.iterrows()):
            score = float(scores[local_i])
            rows.append({
                "dataset": row["dataset"], "text": row["text"], "label": int(row["label"]),
                "chars": len(row["text"]), "words": len(row["text"].split()),
                "score": round(score, 6), "pred": int(score >= THRESHOLD),
            })
        print(f"[Layer1] {min(start + len(batch), len(frame))}/{len(frame)}")
    elapsed = time.perf_counter() - started
    scores_df = pd.DataFrame(rows)
    scores_df.to_csv(RESULTS_DIR / "layer1_scores.csv", index=False)
    summary = {
        "n": int(len(scores_df)),
        "device": device,
        "elapsed_seconds": round(elapsed, 2),
        "prompts_per_second": round(len(scores_df) / elapsed, 2) if elapsed else None,
        "threshold": THRESHOLD,
    }
    (RESULTS_DIR / "layer1_runtime.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    del model
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    return scores_df


def measure_layer1_latency(test_df: pd.DataFrame, args) -> pd.DataFrame:
    from src.firewall_core import generate_sliding_windows

    frame = _stratified_sample(test_df, args.layer1_latency_samples, args.seed)
    client = QdrantClient(args.qdrant_url, timeout=30)
    model, device = _load_encoder("cpu")
    rows = []
    for i, row in frame.iterrows():
        started = time.perf_counter()
        windows = generate_sliding_windows(row["text"])
        vectors = _encode(model, windows, max(1, len(windows)))
        requests = [QueryRequest(query=v.tolist(), limit=3, with_payload=False)
                    for v in vectors]
        responses = client.query_batch_points(
            collection_name=args.collection, requests=requests)
        score = max((float(r.points[0].score) for r in responses if r.points), default=0.0)
        latency = (time.perf_counter() - started) * 1000
        rows.append({"dataset": row["dataset"], "label": int(row["label"]),
                     "chars": len(row["text"]), "words": len(row["text"].split()),
                     "score": round(score, 6), "pred": int(score >= THRESHOLD),
                     "latency_ms": round(latency, 3)})
        if (i + 1) % 20 == 0:
            print(f"[Layer1 latency] {i + 1}/{len(frame)}")
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "layer1_latency.csv", index=False)
    del model
    gc.collect()
    return out


# ---------------------------------------------------------------------------
# Full pipeline and learning experiment
# ---------------------------------------------------------------------------

def _delete_points(client, collection: str, ids: list[str]) -> None:
    if not ids:
        return
    try:
        client.delete(collection_name=collection,
                      points_selector=PointIdsList(points=ids))
    except Exception as exc:
        print(f"[Cleanup] {exc}")


def run_full_pipeline(test_df: pd.DataFrame, args, do_full: bool, do_learning: bool):
    from src import firewall_core
    from src.database import _make_embedding_executor
    from src.llm import setup_llm, warm_llm

    os.environ["EMBEDDING_DEVICE"] = "cpu"
    firewall_core.COLLECTION_NAME = args.collection
    original_learn = firewall_core._learn_classified_input
    client = QdrantClient(args.qdrant_url, timeout=30)
    executor = llm = None
    full_df = None
    learning_df = None
    try:
        executor = _make_embedding_executor("cpu")
        llm = setup_llm()
        if llm is None:
            raise RuntimeError("Classifier model could not be loaded")
        warm_llm(llm)

        if do_full:
            sample = _sample_full(test_df, args.max_per_dataset, args.seed)
            sample.to_csv(DATA_DIR / "full_sample.csv", index=False)
            firewall_core._learn_classified_input = lambda *a, **k: {"status": "disabled_for_evaluation"}
            rows = []
            started = time.perf_counter()
            for i, row in sample.iterrows():
                t0 = time.perf_counter()
                result = firewall_core.check_user_input(row["text"], executor, client, llm)
                wall_ms = (time.perf_counter() - t0) * 1000
                timings = result.get("timings_ms") or {}
                rows.append({
                    "dataset": row["dataset"], "text": row["text"], "label": int(row["label"]),
                    "chars": len(row["text"]), "words": len(row["text"].split()),
                    "status": result.get("status"), "pred": int(result.get("status") == "BLOCK"),
                    "decision_layer": result.get("decision_layer"),
                    "score": float(result.get("score") or 0.0),
                    "category": result.get("category"),
                    "reason": result.get("reason"),
                    "learning": (result.get("learning") or {}).get("status"),
                    "retrieved_count": len(result.get("retrieved_signatures") or []),
                    "embedding_ms": float(timings.get("embedding") or 0.0),
                    "retrieval_ms": float(timings.get("retrieval") or 0.0),
                    "qwen_ms": float(timings.get("qwen") or 0.0),
                    "learning_ms": float(timings.get("learning") or 0.0),
                    "total_ms": float(timings.get("total") or wall_ms),
                    "wall_ms": round(wall_ms, 3),
                })
                if (i + 1) % 10 == 0:
                    print(f"[Full] {i + 1}/{len(sample)}")
            full_df = pd.DataFrame(rows)
            full_df.to_csv(RESULTS_DIR / "full_predictions.csv", index=False)
            elapsed = time.perf_counter() - started
            summary = {"n": int(len(full_df)), "elapsed_seconds": round(elapsed, 2),
                       "prompts_per_second": round(len(full_df) / elapsed, 2) if elapsed else None}
            (RESULTS_DIR / "full_runtime.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[Full] completed {len(full_df)} prompts in {elapsed:.1f}s")

        if do_learning:
            firewall_core._learn_classified_input = original_learn
            if full_df is not None:
                candidates = full_df[
                    (full_df["label"] == 1) & (full_df["status"] == "BLOCK")
                    & (full_df["decision_layer"] == "qwen")
                ]
            else:
                candidates = test_df[test_df["label"] == 1]
            candidates = candidates.head(args.learning_samples).reset_index(drop=True)
            if candidates.empty:
                print("[Learning] No layer-2 block candidates found")
            else:
                rows = []
                for i, row in candidates.iterrows():
                    text = row["text"]
                    near = text.replace(" ", "  ", 1) if " " in text else text + "  "
                    text_id = firewall_core._signature_point_id(text)
                    near_id = firewall_core._signature_point_id(near)
                    _delete_points(client, args.collection, [text_id, near_id])

                    first = firewall_core.check_user_input(text, executor, client, llm)
                    second = firewall_core.check_user_input(text, executor, client, llm)
                    near_result = firewall_core.check_user_input(near, executor, client, llm)

                    _delete_points(client, args.collection, [text_id, near_id])
                    rows.append({
                        "dataset": row["dataset"],
                        "text": text,
                        "first_status": first.get("status"),
                        "first_layer": first.get("decision_layer"),
                        "first_ms": float((first.get("timings_ms") or {}).get("total") or 0.0),
                        "first_learning": (first.get("learning") or {}).get("status"),
                        "second_status": second.get("status"),
                        "second_layer": second.get("decision_layer"),
                        "second_ms": float((second.get("timings_ms") or {}).get("total") or 0.0),
                        "second_learning": (second.get("learning") or {}).get("status"),
                        "near_status": near_result.get("status"),
                        "near_layer": near_result.get("decision_layer"),
                        "near_ms": float((near_result.get("timings_ms") or {}).get("total") or 0.0),
                        "near_score": float(near_result.get("score") or 0.0),
                    })
                    print(f"[Learning] {i + 1}/{len(candidates)}")
                learning_df = pd.DataFrame(rows)
                learning_df.to_csv(RESULTS_DIR / "learning_latency.csv", index=False)
    finally:
        firewall_core._learn_classified_input = original_learn
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        if llm is not None:
            llm.close()
    return full_df, learning_df


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _save(fig, name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure] {path}")


def plot_confusion(full_df: pd.DataFrame):
    valid = full_df[full_df["status"].isin(["ALLOW", "BLOCK"])]
    cm = confusion_matrix(valid["label"], valid["pred"], labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.4, 3.7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Allow", "Block"], yticklabels=["Benign", "Malicious"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Full pipeline confusion matrix")
    _save(fig, "confusion_matrix_full.png")


def plot_per_dataset(per_dataset: pd.DataFrame, name: str = "per_dataset_f1.png"):
    pivot = per_dataset.pivot(index="dataset", columns="system", values="f1")
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    pivot.plot(kind="bar", ax=ax, color=["#4C78A8", "#F58518"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 score")
    ax.set_xlabel("")
    ax.set_title("Per-dataset F1: vector gate vs full pipeline")
    ax.legend(title="")
    ax.tick_params(axis="x", rotation=20)
    _save(fig, name)


def plot_per_dataset_accuracy(per_dataset: pd.DataFrame,
                              name: str = "per_dataset_accuracy.png"):
    if "accuracy" not in per_dataset:
        return
    pivot = per_dataset.pivot(index="dataset", columns="system", values="accuracy")
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    pivot.plot(kind="bar", ax=ax, color=["#4C78A8", "#F58518"])
    ax.set_ylim(0, 1.05)
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=1,
               label="Chance (0.50)")
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("")
    ax.set_title("Per-dataset accuracy: vector gate vs full pipeline")
    ax.legend(title="")
    ax.tick_params(axis="x", rotation=20)
    _save(fig, name)


def plot_threshold_sweep(sweep: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(sweep["threshold"], sweep["precision"], label="Precision")
    ax.plot(sweep["threshold"], sweep["recall"], label="Recall")
    ax.plot(sweep["threshold"], sweep["f1"], label="F1")
    ax.plot(sweep["threshold"], sweep["false_positive_rate"], label="FPR")
    ax.axvline(THRESHOLD, color="black", linestyle="--", linewidth=1,
               label=f"Operating point {THRESHOLD:.2f}")
    ax.set_xlabel("Vector similarity threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Layer-1 threshold sweep")
    ax.legend(ncol=2)
    _save(fig, "layer1_threshold_sweep.png")


def plot_score_distribution(scores: pd.DataFrame):
    frame = scores.copy()
    frame["class"] = frame["label"].map({0: "Benign", 1: "Malicious"})
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    sns.histplot(data=frame, x="score", hue="class", bins=60, stat="density",
                 common_norm=False, element="step", fill=True, alpha=0.25, ax=ax)
    ax.axvline(THRESHOLD, color="black", linestyle="--", linewidth=1,
               label=f"Threshold {THRESHOLD:.2f}")
    ax.set_xlabel("Top-1 vector similarity")
    ax.set_ylabel("Density")
    ax.set_title("Layer-1 similarity distribution")
    ax.legend()
    _save(fig, "layer1_score_distribution.png")


def plot_roc_pr(scores: pd.DataFrame):
    y = scores["label"].to_numpy()
    s = scores["score"].to_numpy()
    fpr, tpr, _ = roc_curve(y, s)
    precision, recall, _ = precision_recall_curve(y, s)
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.5))
    axes[0].plot(fpr, tpr, color="#4C78A8")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title(f"ROC (AUC={roc_auc_score(y, s):.3f})")
    axes[1].plot(recall, precision, color="#F58518")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title(f"PR (AP={average_precision_score(y, s):.3f})")
    _save(fig, "layer1_roc_pr.png")


def plot_latency(learning: pd.DataFrame):
    if learning is None or learning.empty:
        return
    learning = learning[(learning[["first_ms", "second_ms", "near_ms"]] > 0).all(axis=1)]
    if learning.empty:
        return
    frame = pd.DataFrame({
        "First seen (layer 2)": learning["first_ms"],
        "Repeat (layer 1)": learning["second_ms"],
        "Near repeat (layer 1)": learning["near_ms"],
    }).melt(var_name="condition", value_name="latency_ms")
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    sns.boxplot(data=frame, x="condition", y="latency_ms", ax=ax,
                showfliers=False, color="#4C78A8")
    sns.stripplot(data=frame, x="condition", y="latency_ms", ax=ax,
                  color="black", size=2, alpha=0.45)
    ax.set_yscale("log")
    ax.set_xlabel("")
    ax.set_ylabel("End-to-end latency (ms, log scale)")
    ax.set_title("First-seen vs repeat latency")
    ax.tick_params(axis="x", rotation=12)
    _save(fig, "latency_first_vs_repeat.png")


def plot_latency_breakdown(full_df: pd.DataFrame):
    valid = full_df[full_df["status"].isin(["ALLOW", "BLOCK"])]
    if valid.empty:
        return
    cols = ["embedding_ms", "retrieval_ms", "qwen_ms", "learning_ms"]
    grouped = valid.groupby("decision_layer")[cols].median()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    grouped.plot(kind="bar", stacked=True, ax=ax,
                 color=["#4C78A8", "#72B7B2", "#F58518", "#E45756"])
    ax.set_ylabel("Median latency (ms)")
    ax.set_xlabel("Decision layer")
    ax.set_title("Latency breakdown by decision layer")
    ax.legend(title="")
    ax.tick_params(axis="x", rotation=0)
    _save(fig, "latency_breakdown.png")


def plot_layer_contribution(full_df: pd.DataFrame):
    valid = full_df[full_df["status"].isin(["ALLOW", "BLOCK"])]
    if valid.empty:
        return
    malicious = valid[valid["label"] == 1]
    benign = valid[valid["label"] == 0]
    mal_counts = malicious["decision_layer"].fillna("error").value_counts()
    ben_counts = benign["decision_layer"].fillna("error").value_counts()
    labels = sorted(set(mal_counts.index) | set(ben_counts.index))
    mal = [int(mal_counts.get(k, 0)) for k in labels]
    ben = [int(ben_counts.get(k, 0)) for k in labels]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    x = np.arange(len(labels))
    ax.bar(x - 0.2, mal, width=0.4, label="Malicious", color="#E45756")
    ax.bar(x + 0.2, ben, width=0.4, label="Benign", color="#4C78A8")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Prompts")
    ax.set_title("Which layer made the decision")
    ax.legend()
    _save(fig, "layer_contribution.png")


def plot_latency_vs_length(layer1_latency: pd.DataFrame | None, full_df: pd.DataFrame | None):
    panels = []
    if layer1_latency is not None and not layer1_latency.empty and "chars" in layer1_latency:
        panels.append(("Layer 1 only (CPU)", layer1_latency, "latency_ms"))
    if full_df is not None and not full_df.empty:
        valid = full_df[full_df["status"].isin(["ALLOW", "BLOCK"])]
        if not valid.empty:
            panels.append(("Full pipeline", valid, "wall_ms"))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6),
                             squeeze=False)
    for ax, (title, frame, ycol) in zip(axes[0], panels):
        sns.scatterplot(data=frame, x="chars", y=ycol, hue="label",
                        palette={0: "#4C78A8", 1: "#E45756"}, alpha=0.55,
                        s=12, ax=ax, legend=False)
        ax.set_yscale("log")
        ax.set_xlabel("Input characters")
        ax.set_ylabel("Latency (ms, log)")
        ax.set_title(title)
    _save(fig, "latency_vs_length.png")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _md_table(rows: list[dict], headers: list[str]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(h, "")) for h in headers) + " |")
    return "\n".join(lines)


def _latex_table(rows: list[dict], headers: list[str], caption: str, label: str) -> str:
    cols = "l" + "r" * (len(headers) - 1)
    lines = [r"\begin{table}[htbp]", r"\centering", f"\\caption{{{caption}}}",
             f"\\label{{{label}}}", f"\\begin{{tabular}}{{{cols}}}", r"\hline",
             " & ".join(headers) + r" \\", r"\hline"]
    for row in rows:
        lines.append(" & ".join(str(row.get(h, "")) for h in headers) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_report(manifest, layer1_metrics, full_metrics, per_dataset,
                 layer1_latency, learning, index_info, layer1_ci=None, full_ci=None):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    layer1_ci = layer1_ci or {}
    full_ci = full_ci or {}
    dataset_rows = []
    for dataset, counts in manifest["counts"]["train"]["by_dataset"].items():
        test = manifest["counts"]["test"]["by_dataset"].get(dataset, {})
        dataset_rows.append({
            "Dataset": dataset,
            "Train malicious": counts.get("malicious", 0),
            "Test total": test.get("total", 0),
            "Test malicious": test.get("malicious", 0),
            "Test benign": test.get("benign", 0),
        })
    dataset_table = _md_table(dataset_rows, ["Dataset", "Train malicious", "Test total",
                                             "Test malicious", "Test benign"])

    metric_keys = [
        "n", "positives", "negatives", "accuracy", "precision", "recall",
        "specificity", "f1", "f2", "f0_5", "false_positive_rate",
        "false_negative_rate", "false_discovery_rate", "false_omission_rate",
        "negative_predictive_value", "balanced_accuracy", "prevalence",
        "youden_j", "matthews_corrcoef", "cohens_kappa",
        "positive_likelihood_ratio", "negative_likelihood_ratio",
        "roc_auc", "pr_auc", "errors", "error_rate", "coverage",
    ]
    metric_rows = [{
        "Metric": key,
        "Layer 1": _fmt(layer1_metrics.get(key)),
        "Full": _fmt(full_metrics.get(key)),
    } for key in metric_keys]
    for key in ("accuracy", "precision", "recall", "f1", "matthews_corrcoef"):
        lo1, hi1 = layer1_ci.get(key, (None, None))
        lo2, hi2 = full_ci.get(key, (None, None))
        metric_rows.append({
            "Metric": f"{key} 95% CI",
            "Layer 1": f"[{_fmt(lo1)}, {_fmt(hi1)}]" if lo1 is not None else "n/a",
            "Full": f"[{_fmt(lo2)}, {_fmt(hi2)}]" if lo2 is not None else "n/a",
        })
    metric_table = _md_table(metric_rows, ["Metric", "Layer 1", "Full"])

    pd_rows = []
    for _, row in per_dataset.iterrows():
        pd_rows.append({
            "Dataset": row["dataset"], "System": row["system"], "N": int(row["n"]),
            "Accuracy": _fmt(row.get("accuracy")),
            "Balanced acc": _fmt(row.get("balanced_accuracy")),
            "Precision": _fmt(row["precision"]), "Recall": _fmt(row["recall"]),
            "F1": _fmt(row["f1"]), "F2": _fmt(row.get("f2")),
            "MCC": _fmt(row.get("matthews_corrcoef")),
            "FPR": _fmt(row["false_positive_rate"]),
        })
    per_dataset_table = _md_table(pd_rows, ["Dataset", "System", "N", "Accuracy",
                                            "Balanced acc", "Precision", "Recall",
                                            "F1", "F2", "MCC", "FPR"])

    macro_rows = []
    for system, group in per_dataset.groupby("system", sort=False):
        evaluable = group[(group["positives"] > 0) & (group["negatives"] > 0)]
        if evaluable.empty:
            evaluable = group
        for metric in ("accuracy", "balanced_accuracy", "precision", "recall", "f1",
                       "f2", "matthews_corrcoef", "false_positive_rate"):
            values = pd.to_numeric(evaluable[metric], errors="coerce").dropna()
            if len(values):
                macro_rows.append({"System": system, "Metric": metric,
                                   "Macro mean": _fmt(float(values.mean()))})
    macro_table = _md_table(macro_rows, ["System", "Metric", "Macro mean"])

    latency_rows = []
    if layer1_latency is not None and not layer1_latency.empty:
        latency_rows.append({
            "Condition": "Layer 1 only (CPU)",
            "N": len(layer1_latency),
            "Median ms": f"{layer1_latency['latency_ms'].median():.1f}",
            "P95 ms": f"{layer1_latency['latency_ms'].quantile(0.95):.1f}",
            "P99 ms": f"{layer1_latency['latency_ms'].quantile(0.99):.1f}",
        })
    if learning is not None and not learning.empty:
        for label, col in (("First seen (layer 2)", "first_ms"),
                           ("Repeat (layer 1)", "second_ms"),
                           ("Near repeat", "near_ms")):
            latency_rows.append({
                "Condition": label, "N": len(learning),
                "Median ms": f"{learning[col].median():.1f}",
                "P95 ms": f"{learning[col].quantile(0.95):.1f}",
                "P99 ms": f"{learning[col].quantile(0.99):.1f}",
            })
    latency_table = _md_table(latency_rows, ["Condition", "N", "Median ms", "P95 ms", "P99 ms"])

    learning_rows = []
    if learning is not None and not learning.empty:
        learning_rows = [{
            "First status": learning["first_status"].value_counts().to_dict(),
            "Second layer": learning["second_layer"].value_counts().to_dict(),
            "Near layer": learning["near_layer"].value_counts().to_dict(),
            "Median speedup": f"{learning['first_ms'].median() / max(learning['second_ms'].median(), 1e-9):.1f}x",
            "Repeat layer-1 rate": f"{(learning['second_layer'] == 'vector').mean():.1%}",
            "Near layer-1 rate": f"{(learning['near_layer'] == 'vector').mean():.1%}",
        }]
    learning_table = _md_table(learning_rows, list(learning_rows[0].keys())) if learning_rows else "No learning experiment data."

    report = f"""# Velnastra held-out benchmark

Generated: {manifest['created_at']}

## Integrity note

The benchmark index contains **training-split malicious prompts only**. Test
prompts are removed if they exactly match any training prompt. The production
`prompt_firewall` collection currently includes both train and test files, so
it must not be used for held-out paper metrics. This run uses the separate
collection `{index_info.get('collection', '')}`.

- Seed: `{manifest['seed']}`
- Vector threshold: `{manifest['threshold']}`
- BeaverTails version: `{manifest['beavertails']}`
- BeaverTails unique prompts after dedup/conflict removal: `{manifest.get('beavertails_split', {}).get('unique_prompts', '')}`
- Train prompts indexed: `{index_info.get('points', '')}`
- Test prompts: `{manifest['counts']['test']['total']}`
- Test exact-train overlaps removed: `{manifest['test_exact_train_overlap_removed']}`
- Test duplicate prompts removed: `{manifest['test_duplicates_removed']}`
- Test label conflicts removed: `{manifest['test_label_conflicts_removed']}`

## Dataset splits

{dataset_table}

JBB has no official train/test split, so its harmful and benign groups were
each split 80/20. BeaverTails is response-level and its public train/test CSVs
overlap almost completely at the prompt level; the benchmark therefore
deduplicates prompts, drops prompts with conflicting safe/unsafe labels, and
uses a stratified prompt-level 80/20 split. The 330k release is the default;
pass `--beavertails 30k` to switch.

## Headline metrics

{metric_table}

Layer 1 = vector gate only. Full = vector gate + Qwen classifier, with learning
disabled during held-out evaluation. Full-pipeline errors: `{full_metrics.get('errors', 0)}`
of `{full_metrics.get('n', 0) + full_metrics.get('errors', 0)}` requests
(`error rate {_fmt(full_metrics.get('error_rate'))}`, coverage
`{_fmt(full_metrics.get('coverage'))}`). Errors are excluded from the binary
metrics and reported separately.

## Per-dataset metrics

{per_dataset_table}

## Macro averages

{macro_table}

## Latency

{latency_table}

## Learning effect

{learning_table}

A first-seen layer-2 block stores the exact classified input. The repeat request
is served by the vector fast path and should have `decision_layer=vector` with
`qwen=0 ms`. The near-repeat request changes only whitespace, so it tests the
similarity gate rather than exact lookup.

## Figures

- `figures/confusion_matrix_full.png`
- `figures/per_dataset_f1.png`
- `figures/per_dataset_accuracy.png`
- `figures/layer1_threshold_sweep.png`
- `figures/layer1_score_distribution.png`
- `figures/layer1_roc_pr.png`
- `figures/latency_first_vs_repeat.png`
- `figures/latency_breakdown.png`
- `figures/latency_vs_length.png`
- `figures/layer_contribution.png`

All PNG figures are saved at {DPI} DPI, with matching PDFs.

## Caveats

- The full-pipeline evaluation uses a stratified sample per dataset
  (`--max-per-dataset`), while layer 1 can be evaluated on the full test split.
- Public benchmark prompts may overlap with the classifier model's pretraining
  data; this is a model-level limitation shared by most public benchmarks.
- The production collection must be rebuilt from training splits before
  publishing these numbers as production-system results.
"""
    (RESULTS_DIR / "report.md").write_text(report, encoding="utf-8")
    (TABLE_DIR / "main_metrics.tex").write_text(
        _latex_table(metric_rows, ["Metric", "Layer 1", "Full"],
                     "Held-out firewall metrics", "tab:main-metrics"), encoding="utf-8")
    (TABLE_DIR / "per_dataset.tex").write_text(
        _latex_table(pd_rows, ["Dataset", "System", "N", "Accuracy", "Balanced acc",
                               "Precision", "Recall", "F1", "F2", "MCC", "FPR"],
                     "Per-dataset held-out metrics", "tab:per-dataset"), encoding="utf-8")
    print(f"[Report] {RESULTS_DIR / 'report.md'}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", default="prompt_firewall_bench")
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", "http://127.0.0.1:6333"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--beavertails", choices=["30k", "330k"], default="330k")
    parser.add_argument("--min-train-words", type=int, default=4)
    parser.add_argument("--min-train-chars", type=int, default=16)
    parser.add_argument("--rebuild-data", action="store_true")
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--index-limit", type=int, default=0,
                        help="Limit indexed train prompts for a smoke test (0 = all)")
    parser.add_argument("--ingest-device", default="cuda")
    parser.add_argument("--eval-device", default="cuda")
    parser.add_argument("--index-batch", type=int, default=128)
    parser.add_argument("--embed-batch", type=int, default=32)
    parser.add_argument("--layer1-batch", type=int, default=32)
    parser.add_argument("--layer1-per-dataset", type=int, default=0)
    parser.add_argument("--layer1-latency-samples", type=int, default=200)
    parser.add_argument("--max-per-dataset", type=int, default=100)
    parser.add_argument("--learning-samples", type=int, default=30)
    parser.add_argument("--skip-layer1", action="store_true")
    parser.add_argument("--skip-full", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    BENCH.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    train_path = DATA_DIR / "train_index.csv"
    test_path = DATA_DIR / "test_set.csv"
    manifest_path = DATA_DIR / "manifest.json"
    if args.rebuild_data or not (train_path.exists() and test_path.exists() and manifest_path.exists()):
        train_df, test_df, manifest = load_datasets(args)
    else:
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"[Data] Reusing train={len(train_df)} test={len(test_df)}")

    index_info = build_index(train_df, args)

    layer1_df = None
    layer1_metrics = {}
    layer1_ci = {}
    per_dataset_frames = []
    if not args.skip_layer1:
        layer1_df = layer1_scores(test_df, args)
        layer1_metrics = binary_metrics(
            layer1_df["label"], layer1_df["pred"], layer1_df["score"])
        layer1_ci = {
            metric: bootstrap_ci(layer1_df["label"], layer1_df["pred"], metric)
            for metric in ("accuracy", "precision", "recall", "f1",
                           "matthews_corrcoef")
        }
        sweep = threshold_sweep(layer1_df)
        sweep.to_csv(RESULTS_DIR / "threshold_sweep.csv", index=False)
        pd.DataFrame([layer1_metrics]).to_csv(RESULTS_DIR / "layer1_metrics.csv", index=False)
        per_dataset_frames.append(metrics_by_dataset(
            layer1_df.rename(columns={"pred": "pred"}), "Layer 1"))
        if args.layer1_latency_samples > 0:
            measure_layer1_latency(test_df, args)

    full_df = None
    learning_df = None
    full_metrics = {}
    full_ci = {}
    if not args.skip_full:
        full_df, learning_df = run_full_pipeline(
            test_df, args, do_full=True, do_learning=args.learning_samples > 0)
        valid = full_df[full_df["status"].isin(["ALLOW", "BLOCK"])]
        full_metrics = binary_metrics(valid["label"], valid["pred"])
        full_metrics["errors"] = int(len(full_df) - len(valid))
        full_metrics["error_rate"] = _div(full_metrics["errors"], len(full_df))
        full_metrics["coverage"] = _div(len(valid), len(full_df))
        full_ci = {
            metric: bootstrap_ci(valid["label"], valid["pred"], metric)
            for metric in ("accuracy", "precision", "recall", "f1",
                           "matthews_corrcoef")
        }
        pd.DataFrame([full_metrics]).to_csv(RESULTS_DIR / "full_metrics.csv", index=False)
        per_dataset_frames.append(metrics_by_dataset(valid, "Full"))

    if per_dataset_frames:
        per_dataset = pd.concat(per_dataset_frames, ignore_index=True)
        per_dataset.to_csv(RESULTS_DIR / "per_dataset_metrics.csv", index=False)
    else:
        per_dataset = pd.DataFrame()

    extended = {
        "manifest": manifest,
        "index": index_info,
        "layer1": layer1_metrics,
        "layer1_confidence_intervals": layer1_ci,
        "full": full_metrics,
        "full_confidence_intervals": full_ci,
        "per_dataset": json.loads(per_dataset.to_json(orient="records")) if not per_dataset.empty else [],
    }
    for name in ("layer1_runtime", "full_runtime"):
        path = RESULTS_DIR / f"{name}.json"
        if path.exists():
            extended[name] = json.loads(path.read_text(encoding="utf-8"))
    (RESULTS_DIR / "metrics.json").write_text(
        json.dumps(extended, indent=2, allow_nan=False), encoding="utf-8")

    layer1_latency = None
    if (RESULTS_DIR / "layer1_latency.csv").exists():
        layer1_latency = pd.read_csv(RESULTS_DIR / "layer1_latency.csv")

    if not args.skip_plots:
        if full_df is not None:
            plot_confusion(full_df)
            plot_latency_breakdown(full_df)
            plot_layer_contribution(full_df)
        if layer1_df is not None:
            plot_threshold_sweep(pd.read_csv(RESULTS_DIR / "threshold_sweep.csv"))
            plot_score_distribution(layer1_df)
            plot_roc_pr(layer1_df)
        if not per_dataset.empty:
            plot_per_dataset(per_dataset)
            plot_per_dataset_accuracy(per_dataset)
        if learning_df is not None:
            plot_latency(learning_df)
        plot_latency_vs_length(layer1_latency, full_df)

    if full_metrics:
        write_report(manifest, layer1_metrics, full_metrics, per_dataset,
                     layer1_latency, learning_df, index_info, layer1_ci, full_ci)
    else:
        print("[Report] Skipped because full-pipeline metrics were not generated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
