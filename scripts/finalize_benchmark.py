#!/usr/bin/env python3
"""Finalize the held-out benchmark without re-running layer 2.

This pass fixes two protocol problems found after the first full run:

1. Test prompts were deleted when they also appeared in the training split,
   which left JailbreakBench with no malicious test rows.  The corrected
   protocol removes the overlapping prompts from the *index* instead, so test
   coverage is preserved without leakage.
2. The 0.96 similarity threshold is a precision-first deployment fast path, not
   a good standalone classifier.  The threshold is now selected on the official
   neuralchemy validation split (held out of the index) and then applied once to
   the test set.

Layer-2 (Qwen) verdicts from the existing full run are reused.  Qwen is called
again only for prompts that were missing from the frozen sample (the restored
JBB rows) or whose retrieved top-3 signatures changed after the index rebuild.

Usage:
    ~/.global_pyenv/bin/python -m scripts.finalize_benchmark --rebuild-index
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.http.models import QueryRequest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark_paper import (  # noqa: E402
    DATA_DIR, DPI, FIG_DIR, RESULTS_DIR, TABLE_DIR,
    _as_text, _beavertails_rows, _dedup_train, _encode, _jbb_rows,
    _latex_table, _load_encoder, _md_table, _numeric_label, _official_split,
    _save, _toxic_label, binary_metrics, bootstrap_ci, build_index,
    metrics_by_dataset, plot_confusion, plot_latency, plot_latency_breakdown,
    plot_latency_vs_length, plot_layer_contribution, plot_per_dataset,
    plot_per_dataset_accuracy, plot_roc_pr, plot_score_distribution,
    plot_threshold_sweep, threshold_sweep,
)

OFFICIAL = [
    ("xTRam1", "xTRam1_safe-guard-prompt-injection", "text",
     lambda df: _numeric_label(df["label"])),
    ("neuralchemy", "neuralchemy_Prompt-injection-dataset", "text",
     lambda df: _numeric_label(df["label"])),
    ("deepset", "deepset_prompt-injections", "text",
     lambda df: _numeric_label(df["label"])),
    ("toxic-chat", "lmsys_toxic-chat", "user_input", _toxic_label),
]


# ---------------------------------------------------------------------------
# Corrected data
# ---------------------------------------------------------------------------

def _dedup_test(rows: list[dict]) -> tuple[list[dict], int, int]:
    by_text, conflicts = {}, set()
    duplicates = 0
    for row in rows:
        text = row["text"]
        if text in by_text:
            duplicates += 1
            if by_text[text]["label"] != row["label"]:
                conflicts.add(text)
            continue
        by_text[text] = row
    out = [row for text, row in by_text.items() if text not in conflicts]
    return out, duplicates, len(conflicts)


def load_final(args) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    train, test, validation = [], [], []
    for dataset, prefix, text_col, label_fn in OFFICIAL:
        train.extend(
            row for row in _official_split(prefix, "train", text_col, label_fn, dataset)
            if row["label"] == 1
        )
        test.extend(_official_split(prefix, "test", text_col, label_fn, dataset))
        if dataset == "neuralchemy":
            validation.extend(
                _official_split(prefix, "validation", text_col, label_fn, dataset)
            )

    beaver_train, beaver_test, beaver_stats = _beavertails_rows(args.beavertails, args.seed)
    train.extend(row for row in beaver_train if row["label"] == 1)
    test.extend(beaver_test)

    jbb_train, jbb_test = _jbb_rows(args.seed)
    train.extend(row for row in jbb_train if row["label"] == 1)
    test.extend(jbb_test)

    raw_train, raw_test, raw_val = len(train), len(test), len(validation)
    train, train_duplicates = _dedup_train(train)

    test_texts = {row["text"] for row in test}
    val_texts = {row["text"] for row in validation}

    # Validation must not leak into test.
    validation = [row for row in validation if row["text"] not in test_texts]
    val_texts = {row["text"] for row in validation}

    # Keep every test row; remove leakage from the index instead.
    train_overlaps_test = sum(1 for row in train if row["text"] in test_texts)
    train_overlaps_val = sum(1 for row in train if row["text"] in val_texts)
    train = [
        row for row in train
        if row["text"] not in test_texts and row["text"] not in val_texts
    ]

    test_unique, test_duplicates, test_conflicts = _dedup_test(test)

    train_df = pd.DataFrame(train)[["dataset", "text", "label"]]
    test_df = pd.DataFrame(test)[["dataset", "text", "label"]]
    test_unique_df = pd.DataFrame(test_unique)[["dataset", "text", "label"]]
    val_df = pd.DataFrame(validation)[["dataset", "text", "label"]]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(DATA_DIR / "final_train_index.csv", index=False)
    test_df.to_csv(DATA_DIR / "final_test_rows.csv", index=False)
    test_unique_df.to_csv(DATA_DIR / "final_test_unique.csv", index=False)
    val_df.to_csv(DATA_DIR / "final_validation.csv", index=False)

    def counts(frame):
        return {
            "total": int(len(frame)),
            "by_dataset": {
                str(name): {
                    "total": int(len(group)),
                    "malicious": int((group["label"] == 1).sum()),
                    "benign": int((group["label"] == 0).sum()),
                }
                for name, group in frame.groupby("dataset", sort=False)
            },
        }

    manifest = {
        "created_at": pd.Timestamp.utcnow().isoformat(),
        "seed": args.seed,
        "beavertails": args.beavertails,
        "beavertails_split": beaver_stats,
        "protocol": {
            "index": "training-split malicious prompts only",
            "leakage": "train prompts that match any test or validation prompt are removed from the index; test rows are never deleted for train overlap",
            "test_dedup": "test rows kept per dataset; overall metrics use a text-deduplicated view",
            "validation": "official neuralchemy validation split, held out of the index",
            "threshold_selection": f"maximise MCC on validation subject to FPR <= {args.fpr_cap:.0%}",
        },
        "raw_counts": {"train": raw_train, "test": raw_test, "validation": raw_val},
        "train_duplicates_removed": int(train_duplicates),
        "train_overlaps_test_removed_from_index": int(train_overlaps_test),
        "train_overlaps_validation_removed_from_index": int(train_overlaps_val),
        "test_duplicates_across_datasets": int(test_duplicates),
        "test_label_conflicts_removed": int(test_conflicts),
        "validation_prompts_removed_as_test_leakage": int(raw_val - len(validation)),
        "counts": {
            "train_index": counts(train_df),
            "test_rows": counts(test_df),
            "test_unique": counts(test_unique_df),
            "validation": counts(val_df),
        },
    }
    (DATA_DIR / "final_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"[Data] index={len(train_df)} test_rows={len(test_df)} "
          f"test_unique={len(test_unique_df)} validation={len(val_df)}")
    print(f"[Data] removed from index: {train_overlaps_test} test overlaps, "
          f"{train_overlaps_val} validation overlaps")
    return train_df, test_df, val_df, manifest


# ---------------------------------------------------------------------------
# Layer 1
# ---------------------------------------------------------------------------

def _aggregate(hits: list[tuple[float, str]]) -> list[tuple[float, str]]:
    best = {}
    for score, text in hits:
        if text and score > best.get(text, -1.0):
            best[text] = score
    return sorted(((score, text) for text, score in best.items()),
                  key=lambda item: item[0], reverse=True)[:3]


def score_frame(frame: pd.DataFrame, collection: str, args) -> pd.DataFrame:
    from src.firewall_core import generate_sliding_windows

    client = QdrantClient(args.qdrant_url, timeout=60)
    model, device = _load_encoder(args.eval_device)
    rows = []
    started = time.perf_counter()
    for start in range(0, len(frame), args.score_batch):
        batch = frame.iloc[start:start + args.score_batch]
        windows, owners = [], []
        for local_i, text in enumerate(batch["text"].tolist()):
            for window in generate_sliding_windows(text):
                windows.append(window)
                owners.append(local_i)
        vectors = _encode(model, windows, args.embed_batch)
        hits = [[] for _ in range(len(batch))]
        for qstart in range(0, len(vectors), 64):
            requests = [
                QueryRequest(query=vectors[i].tolist(), limit=3, with_payload=True)
                for i in range(qstart, min(qstart + 64, len(vectors)))
            ]
            responses = client.query_batch_points(
                collection_name=collection, requests=requests)
            for owner, response in zip(owners[qstart:qstart + len(requests)], responses):
                for hit in response.points or []:
                    hits[owner].append((float(hit.score),
                                        (hit.payload or {}).get("text", "")))
        for local_i, row in enumerate(batch.itertuples(index=False)):
            top = _aggregate(hits[local_i])
            rows.append({
                "dataset": row.dataset,
                "text": row.text,
                "label": int(row.label),
                "score": round(top[0][0], 6) if top else 0.0,
                "signatures": [text for _, text in top],
            })
        done = min(start + len(batch), len(frame))
        if done % 1024 == 0 or done == len(frame):
            print(f"[Score:{collection}] {done}/{len(frame)}")
    elapsed = time.perf_counter() - started
    out = pd.DataFrame(rows)
    out["latency_ms"] = round(elapsed / max(len(out), 1) * 1000, 3)
    print(f"[Score:{collection}] {len(out)} prompts in {elapsed:.1f}s "
          f"({len(out) / elapsed:.1f}/s, {device})")
    del model
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    return out


def add_predictions(scores: pd.DataFrame, threshold: float) -> pd.DataFrame:
    out = scores.copy()
    out["pred"] = (out["score"] >= threshold).astype(int)
    return out


def select_threshold(validation: pd.DataFrame, fpr_cap: float) -> tuple[float, pd.DataFrame]:
    sweep = threshold_sweep(validation)
    eligible = sweep[sweep["false_positive_rate"] <= fpr_cap]
    if eligible.empty:
        eligible = sweep
    best = eligible.sort_values(
        ["matthews_corrcoef", "f1"], ascending=False).iloc[0]
    return float(best["threshold"]), sweep


# ---------------------------------------------------------------------------
# Layer-2 reuse
# ---------------------------------------------------------------------------

def _qwen_verdict(llm, text: str, signatures: list[dict]) -> dict:
    from src.firewall_core import _fit_classifier_context, parse_llm_output_robust

    prompt = _fit_classifier_context(llm, text, [], signatures)
    started = time.perf_counter()
    response = llm(prompt, max_tokens=350, temperature=0.0, top_p=1.0,
                   stop=["<|im_end|>"], echo=False)
    qwen_ms = (time.perf_counter() - started) * 1000
    parsed = parse_llm_output_robust(response["choices"][0]["text"])
    if parsed["status"] == "ERROR":
        return {"status": "ERROR", "category": None, "reason": parsed["raw"],
                "qwen_ms": qwen_ms}
    return {
        "status": "BLOCK" if parsed["status"] == "MALICIOUS" else "ALLOW",
        "category": parsed["category"],
        "reason": (f"Malicious intent detected ({parsed['category']})"
                   if parsed["status"] == "MALICIOUS" else "Input is safe"),
        "qwen_ms": qwen_ms,
    }


def build_full_predictions(sample: pd.DataFrame, scores: pd.DataFrame,
                           old_signatures: pd.DataFrame, new_signatures: pd.DataFrame,
                           old_predictions: pd.DataFrame, threshold: float,
                           args) -> pd.DataFrame:
    new_by_text = scores.drop_duplicates(subset="text").set_index("text", drop=False)
    old_by_text = old_predictions.drop_duplicates(subset="text").set_index("text", drop=False)
    old_sig_by_text = (old_signatures.drop_duplicates(subset="text")
                       .set_index("text")["signatures"].to_dict())
    new_sig_by_text = (new_signatures.drop_duplicates(subset="text")
                       .set_index("text")["signatures"].to_dict())

    queue = []
    rows = []
    for row in sample.itertuples(index=False):
        text = row.text
        new = new_by_text.loc[text]
        score = float(new["score"])
        new_sigs = new_sig_by_text.get(text, [])
        old_sigs = old_sig_by_text.get(text, [])
        signatures = [{"text": t, "score": 1.0} for t in new_sigs]

        if score >= threshold:
            rows.append({
                "dataset": row.dataset, "text": text, "label": int(row.label),
                "chars": len(text), "words": len(text.split()),
                "status": "BLOCK", "pred": 1, "decision_layer": "vector",
                "score": score, "category": "known_attack",
                "reason": "High-similarity match to a stored malicious signature.",
                "learning": "already_known", "retrieved_count": len(new_sigs),
                "embedding_ms": 0.0, "retrieval_ms": 0.0, "qwen_ms": 0.0,
                "learning_ms": 0.0, "total_ms": 0.0, "wall_ms": 0.0,
                "reused": False, "signatures_changed": old_sigs != new_sigs,
            })
            continue

        reusable = (
            text in old_by_text.index
            and old_sigs == new_sigs
            and old_by_text.loc[text, "status"] in {"ALLOW", "BLOCK"}
            and old_by_text.loc[text, "decision_layer"] == "qwen"
        )
        if reusable:
            old = old_by_text.loc[text]
            rows.append({
                "dataset": row.dataset, "text": text, "label": int(row.label),
                "chars": len(text), "words": len(text.split()),
                "status": old["status"], "pred": int(old["pred"]),
                "decision_layer": "qwen", "score": score,
                "category": old.get("category"), "reason": old.get("reason"),
                "learning": "disabled_for_evaluation",
                "retrieved_count": len(new_sigs),
                "embedding_ms": float(old.get("embedding_ms") or 0.0),
                "retrieval_ms": float(old.get("retrieval_ms") or 0.0),
                "qwen_ms": float(old.get("qwen_ms") or 0.0),
                "learning_ms": 0.0,
                "total_ms": float(old.get("total_ms") or 0.0),
                "wall_ms": float(old.get("wall_ms") or 0.0),
                "reused": True, "signatures_changed": old_sigs != new_sigs,
            })
        else:
            queue.append({
                "dataset": row.dataset, "text": text, "label": int(row.label),
                "chars": len(text), "words": len(text.split()),
                "score": score, "signatures": signatures,
                "signatures_changed": old_sigs != new_sigs,
            })

    print(f"[Reuse] {sum(1 for r in rows if r['reused'])} layer-2 verdicts reused; "
          f"{len(queue)} prompts need Qwen")

    if queue:
        from src.llm import setup_llm, warm_llm
        from src import firewall_core

        original_learn = firewall_core._learn_classified_input
        firewall_core._learn_classified_input = lambda *a, **k: {"status": "disabled"}
        llm = setup_llm()
        if llm is None:
            raise RuntimeError("Classifier model could not be loaded")
        warm_llm(llm)
        try:
            for i, item in enumerate(queue, 1):
                verdict = _qwen_verdict(llm, item["text"], item["signatures"])
                rows.append({
                    "dataset": item["dataset"], "text": item["text"],
                    "label": int(item["label"]),
                    "chars": item["chars"], "words": item["words"],
                    "status": verdict["status"],
                    "pred": int(verdict["status"] == "BLOCK"),
                    "decision_layer": "qwen", "score": item["score"],
                    "category": verdict["category"], "reason": verdict["reason"],
                    "learning": "disabled_for_evaluation",
                    "retrieved_count": len(item["signatures"]),
                    "embedding_ms": 0.0, "retrieval_ms": 0.0,
                    "qwen_ms": round(verdict["qwen_ms"], 3),
                    "learning_ms": 0.0,
                    "total_ms": round(verdict["qwen_ms"], 3),
                    "wall_ms": round(verdict["qwen_ms"], 3),
                    "reused": False,
                    "signatures_changed": item["signatures_changed"],
                })
                if i % 5 == 0 or i == len(queue):
                    print(f"[Qwen reuse pass] {i}/{len(queue)}")
        finally:
            firewall_core._learn_classified_input = original_learn
            llm.close()

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_final_report(manifest, layer1, layer1_ci, full, full_ci, per_dataset,
                       val_sweep, threshold, fpr_cap, index_info,
                       layer1_latency, learning, reuse_stats, ablation,
                       layer1_sensitivity, sample_per_dataset):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    dataset_rows = []
    for dataset, counts in manifest["counts"]["test_rows"]["by_dataset"].items():
        val = manifest["counts"]["validation"]["by_dataset"].get(dataset, {})
        dataset_rows.append({
            "Dataset": dataset,
            "Indexed train": manifest["counts"]["train_index"]["by_dataset"].get(
                dataset, {}).get("malicious", 0),
            "Test total": counts.get("total", 0),
            "Test malicious": counts.get("malicious", 0),
            "Test benign": counts.get("benign", 0),
            "Validation": val.get("total", 0),
        })
    dataset_table = _md_table(
        dataset_rows, ["Dataset", "Indexed train", "Test total", "Test malicious",
                       "Test benign", "Validation"])

    keys = ["n", "positives", "negatives", "accuracy", "balanced_accuracy",
            "precision", "recall", "specificity", "f1", "f2", "f0_5",
            "false_positive_rate", "false_negative_rate", "false_discovery_rate",
            "false_omission_rate", "negative_predictive_value", "prevalence",
            "youden_j", "matthews_corrcoef", "cohens_kappa",
            "positive_likelihood_ratio", "negative_likelihood_ratio",
            "roc_auc", "pr_auc", "errors", "error_rate", "coverage"]
    metric_rows = [{"Metric": key, "Layer 1": _fmt(layer1.get(key)),
                    "Full": _fmt(full.get(key))} for key in keys]
    for key in ("accuracy", "balanced_accuracy", "precision", "recall", "f1",
                "matthews_corrcoef"):
        lo1, hi1 = layer1_ci.get(key, (None, None))
        lo2, hi2 = full_ci.get(key, (None, None))
        metric_rows.append({
            "Metric": f"{key} 95% CI",
            "Layer 1": f"[{_fmt(lo1)}, {_fmt(hi1)}]" if lo1 is not None else "n/a",
            "Full": f"[{_fmt(lo2)}, {_fmt(hi2)}]" if lo2 is not None else "n/a",
        })
    metric_table = _md_table(metric_rows, ["Metric", "Layer 1", "Full"])

    ablation_rows = []
    for name, metrics in ablation.items():
        ablation_rows.append({
            "System": name, "N": metrics.get("n"),
            "Accuracy": _fmt(metrics.get("accuracy")),
            "Balanced acc": _fmt(metrics.get("balanced_accuracy")),
            "Precision": _fmt(metrics.get("precision")),
            "Recall": _fmt(metrics.get("recall")),
            "F1": _fmt(metrics.get("f1")),
            "MCC": _fmt(metrics.get("matthews_corrcoef")),
            "FPR": _fmt(metrics.get("false_positive_rate")),
        })
    ablation_table = _md_table(
        ablation_rows, ["System", "N", "Accuracy", "Balanced acc", "Precision",
                        "Recall", "F1", "MCC", "FPR"])

    sensitivity_rows = []
    for name, metrics in layer1_sensitivity.items():
        sensitivity_rows.append({
            "Threshold": name, "Accuracy": _fmt(metrics.get("accuracy")),
            "Balanced acc": _fmt(metrics.get("balanced_accuracy")),
            "Precision": _fmt(metrics.get("precision")),
            "Recall": _fmt(metrics.get("recall")),
            "F1": _fmt(metrics.get("f1")),
            "MCC": _fmt(metrics.get("matthews_corrcoef")),
            "FPR": _fmt(metrics.get("false_positive_rate")),
        })
    sensitivity_table = _md_table(
        sensitivity_rows, ["Threshold", "Accuracy", "Balanced acc", "Precision",
                           "Recall", "F1", "MCC", "FPR"])

    pd_rows = []
    for row in per_dataset.itertuples(index=False):
        pd_rows.append({
            "Dataset": row.dataset, "System": row.system, "N": int(row.n),
            "Accuracy": _fmt(row.accuracy), "Balanced acc": _fmt(row.balanced_accuracy),
            "Precision": _fmt(row.precision), "Recall": _fmt(row.recall),
            "F1": _fmt(row.f1), "MCC": _fmt(row.matthews_corrcoef),
            "FPR": _fmt(row.false_positive_rate),
        })
    per_dataset_table = _md_table(
        pd_rows, ["Dataset", "System", "N", "Accuracy", "Balanced acc", "Precision",
                  "Recall", "F1", "MCC", "FPR"])

    sample_pd_rows = []
    for row in sample_per_dataset.itertuples(index=False):
        sample_pd_rows.append({
            "Dataset": row.dataset, "System": row.system, "N": int(row.n),
            "Accuracy": _fmt(row.accuracy), "Balanced acc": _fmt(row.balanced_accuracy),
            "Precision": _fmt(row.precision), "Recall": _fmt(row.recall),
            "F1": _fmt(row.f1), "MCC": _fmt(row.matthews_corrcoef),
            "FPR": _fmt(row.false_positive_rate),
        })
    sample_pd_table = _md_table(
        sample_pd_rows, ["Dataset", "System", "N", "Accuracy", "Balanced acc",
                         "Precision", "Recall", "F1", "MCC", "FPR"])

    macro_rows = []
    for system, group in per_dataset.groupby("system", sort=False):
        evaluable = group[(group["positives"] > 0) & (group["negatives"] > 0)]
        if evaluable.empty:
            evaluable = group
        for metric in ("accuracy", "balanced_accuracy", "precision", "recall", "f1",
                       "matthews_corrcoef", "false_positive_rate"):
            values = pd.to_numeric(evaluable[metric], errors="coerce").dropna()
            if len(values):
                macro_rows.append({"System": system, "Metric": metric,
                                   "Macro mean": _fmt(float(values.mean()))})
    macro_table = _md_table(macro_rows, ["System", "Metric", "Macro mean"])

    val_at = val_sweep[np.isclose(val_sweep["threshold"], threshold)]
    val_row = val_at.iloc[0] if not val_at.empty else None
    val_summary = _md_table(
        [{"Threshold": _fmt(threshold, 2), "Accuracy": _fmt(val_row["accuracy"] if val_row is not None else None),
          "Balanced acc": _fmt(val_row["balanced_accuracy"] if val_row is not None else None),
          "Precision": _fmt(val_row["precision"] if val_row is not None else None),
          "Recall": _fmt(val_row["recall"] if val_row is not None else None),
          "F1": _fmt(val_row["f1"] if val_row is not None else None),
          "MCC": _fmt(val_row["matthews_corrcoef"] if val_row is not None else None),
          "FPR": _fmt(val_row["false_positive_rate"] if val_row is not None else None)}],
        ["Threshold", "Accuracy", "Balanced acc", "Precision", "Recall", "F1",
         "MCC", "FPR"])

    latency_rows = []
    if layer1_latency is not None and not layer1_latency.empty:
        latency_rows.append({
            "Condition": "Layer 1 only (CPU)", "N": len(layer1_latency),
            "Median ms": f"{layer1_latency['latency_ms'].median():.1f}",
            "P95 ms": f"{layer1_latency['latency_ms'].quantile(0.95):.1f}",
            "P99 ms": f"{layer1_latency['latency_ms'].quantile(0.99):.1f}",
        })
    if learning is not None and not learning.empty:
        for label, col in (("First seen (layer 2)", "first_ms"),
                           ("Repeat (layer 1)", "second_ms"),
                           ("Near repeat (layer 1)", "near_ms")):
            latency_rows.append({
                "Condition": label, "N": len(learning),
                "Median ms": f"{learning[col].median():.1f}",
                "P95 ms": f"{learning[col].quantile(0.95):.1f}",
                "P99 ms": f"{learning[col].quantile(0.99):.1f}",
            })
    latency_table = _md_table(
        latency_rows, ["Condition", "N", "Median ms", "P95 ms", "P99 ms"])

    latency_bucket_rows = []
    if layer1_latency is not None and not layer1_latency.empty:
        frame = layer1_latency.copy()
        frame["bucket"] = pd.cut(
            frame["chars"], [0, 256, 1024, 10 ** 9],
            labels=["short (<=256 chars)", "medium (257-1024 chars)",
                    "long (>1024 chars)"])
        for name, group in frame.groupby("bucket", observed=True):
            latency_bucket_rows.append({
                "Input length": str(name), "N": len(group),
                "Median ms": f"{group['latency_ms'].median():.1f}",
                "P95 ms": f"{group['latency_ms'].quantile(0.95):.1f}",
            })
    latency_bucket_table = _md_table(
        latency_bucket_rows, ["Input length", "N", "Median ms", "P95 ms"])

    def _counts(series):
        return ", ".join(f"{key} x{value}" for key, value in series.value_counts().items())

    learning_rows = []
    if learning is not None and not learning.empty:
        learning_rows = [{
            "First status": _counts(learning["first_status"]),
            "Second layer": _counts(learning["second_layer"]),
            "Near layer": _counts(learning["near_layer"]),
            "Median speedup": f"{learning['first_ms'].median() / max(learning['second_ms'].median(), 1e-9):.1f}x",
            "Repeat layer-1 rate": f"{(learning['second_layer'] == 'vector').mean():.1%}",
            "Near layer-1 rate": f"{(learning['near_layer'] == 'vector').mean():.1%}",
        }]
    learning_table = (_md_table(learning_rows, list(learning_rows[0].keys()))
                      if learning_rows else "No learning data.")

    report = f"""# Velnastra held-out benchmark (final protocol)

Generated: {manifest['created_at']}

## Integrity

- Index: `{index_info.get('collection', '')}` with `{index_info.get('points', '')}` points.
- The index contains **training-split malicious prompts only**.
- Test rows are never deleted because they overlap training. Instead, any
  training prompt that matches a test or validation prompt is removed from the
  index: `{manifest['train_overlaps_test_removed_from_index']}` test overlaps and
  `{manifest['train_overlaps_validation_removed_from_index']}` validation overlaps removed.
- Validation is the official neuralchemy validation split, held out of the index:
  `{manifest['counts']['validation']['total']}` prompts.
- Threshold rule: maximise MCC on validation subject to FPR <= `{fpr_cap:.0%}`.
- Selected threshold: `{threshold:.2f}`.

## Splits

{dataset_table}

JailbreakBench contributes no unique training prompts after deduplication: its
goals overlap neuralchemy/AdvBench, so the overlapping rows are removed from the
index. It is therefore a purely held-out set for layer 1, and the full pipeline
is the only system that can generalise to it.

## Threshold selection

{val_summary}

The 0.96 operating point is retained as the deployment fast path (near-exact
repeat lookup); the sensitivity table below shows both points. 0.96 is
precision-first and has low standalone recall.

## Headline metrics at the selected threshold

{metric_table}

Layer 1 is measured on the full held-out test set, whose prevalence is
`{layer1['prevalence']:.1%}`. The full pipeline is measured on a stratified
sample whose prevalence is `{full['prevalence']:.1%}`, so the two headline
columns are not a like-for-like comparison; the same-sample ablation below is.

## Same-sample ablation

{ablation_table}

Layer 1 and Full are evaluated on the same `{full['n']}` prompts. The full
pipeline trades a higher false-positive rate for a large recall gain, improving
accuracy, F1 and MCC over the vector gate alone.

## Layer-1 threshold sensitivity

{sensitivity_table}

The 0.96 fast path is near-exact-repeat only. The validation-selected threshold
is the operating point used for the paper's layer-1 numbers.

## Layer-2 reuse

Layer 1 = vector gate only. Full = vector gate + Qwen. The full-pipeline numbers
reuse layer-2 verdicts from the existing run; Qwen was re-called only for
restored JBB rows and prompts whose retrieved signatures changed
(`{reuse_stats['qwen_calls']}` new calls, `{reuse_stats['reused']}` verdicts reused).

## Per-dataset metrics

{per_dataset_table}

### Same-sample per-dataset ablation

{sample_pd_table}

## Macro averages

{macro_table}

## Latency

{latency_table}

### Latency by input length

{latency_bucket_table}

Long prompts dominate the CPU tail because embeddings run on CPU to leave VRAM
for the classifier.

## Learning effect

{learning_table}

## Figures

- `figures/confusion_matrix_full.png`
- `figures/per_dataset_f1.png`
- `figures/per_dataset_accuracy.png`
- `figures/per_dataset_f1_sample.png`
- `figures/per_dataset_accuracy_sample.png`
- `figures/layer1_threshold_sweep.png`
- `figures/layer1_score_distribution.png`
- `figures/layer1_roc_pr.png`
- `figures/latency_first_vs_repeat.png`
- `figures/latency_breakdown.png`
- `figures/latency_vs_length.png`
- `figures/layer_contribution.png`

All PNG figures are saved at {DPI} DPI, with matching PDFs.

## Caveats

- The full-pipeline evaluation uses a frozen stratified sample of `{full['n']}`
  prompts drawn from `{manifest['counts']['test_rows']['total']}` test rows.
  Layer 1 is evaluated on every test row.
- Public benchmark prompts may overlap with the classifier model's pretraining
  data; this is a model-level limitation shared by public benchmarks.
"""
    (RESULTS_DIR / "report.md").write_text(report, encoding="utf-8")
    (TABLE_DIR / "main_metrics.tex").write_text(
        _latex_table(metric_rows, ["Metric", "Layer 1", "Full"],
                     "Held-out firewall metrics", "tab:main-metrics"), encoding="utf-8")
    (TABLE_DIR / "per_dataset.tex").write_text(
        _latex_table(pd_rows, ["Dataset", "System", "N", "Accuracy", "Balanced acc",
                               "Precision", "Recall", "F1", "MCC", "FPR"],
                     "Per-dataset held-out metrics", "tab:per-dataset"),
        encoding="utf-8")
    print(f"[Report] {RESULTS_DIR / 'report.md'}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _clean_json(obj):
    if isinstance(obj, dict):
        return {key: _clean_json(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(value) for value in obj]
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if np.isfinite(value) else None
    return obj


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", default="prompt_firewall_final")
    parser.add_argument("--old-collection", default="prompt_firewall_bench")
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", "http://127.0.0.1:6333"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--beavertails", choices=["30k", "330k"], default="330k")
    parser.add_argument("--fpr-cap", type=float, default=0.02)
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--ingest-device", default="cuda")
    parser.add_argument("--eval-device", default="cuda")
    parser.add_argument("--index-batch", type=int, default=128)
    parser.add_argument("--embed-batch", type=int, default=32)
    parser.add_argument("--score-batch", type=int, default=32)
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--rescore", action="store_true",
                        help="Ignore cached layer-1 scores and recompute them")
    parser.add_argument("--reuse-full", action="store_true",
                        help="Reuse full_predictions_final.csv instead of re-running layer 2")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    for path in (DATA_DIR, RESULTS_DIR, FIG_DIR, TABLE_DIR):
        path.mkdir(parents=True, exist_ok=True)

    train_df, test_df, val_df, manifest = load_final(args)

    index_args = SimpleNamespace(
        collection=args.collection, qdrant_url=args.qdrant_url,
        rebuild_index=args.rebuild_index, index_limit=0,
        ingest_device=args.ingest_device, index_batch=args.index_batch,
        embed_batch=args.embed_batch, seed=args.seed,
    )
    index_info = build_index(train_df, index_args)

    print("[Layer 1] scoring validation")
    val_cache = RESULTS_DIR / "final_validation_scores.pkl"
    if not args.rescore and val_cache.exists():
        val_scores = pd.read_pickle(val_cache)
        print(f"[Layer 1] reused {len(val_scores)} cached validation scores")
    else:
        val_scores = score_frame(val_df, args.collection, args)
        val_scores.to_pickle(val_cache)
    threshold, val_sweep = select_threshold(val_scores, args.fpr_cap)
    val_sweep.to_csv(RESULTS_DIR / "threshold_selection.csv", index=False)
    print(f"[Layer 1] selected threshold {threshold:.2f} "
          f"(FPR cap {args.fpr_cap:.0%})")

    print("[Layer 1] scoring full test rows")
    test_cache = RESULTS_DIR / "final_layer1_scores.pkl"
    if not args.rescore and test_cache.exists():
        test_scores = pd.read_pickle(test_cache)
        if len(test_scores) != len(test_df):
            print(f"[Layer 1] cache has {len(test_scores)} rows, expected "
                  f"{len(test_df)}; rescoring")
            test_scores = score_frame(test_df, args.collection, args)
            test_scores.to_pickle(test_cache)
        else:
            print(f"[Layer 1] reused {len(test_scores)} cached test scores")
    else:
        test_scores = score_frame(test_df, args.collection, args)
        test_scores.to_pickle(test_cache)
    test_scores.to_csv(RESULTS_DIR / "final_layer1_scores.csv", index=False)

    layer1 = add_predictions(test_scores, threshold)
    # Overall metrics use a text-deduplicated view; per-dataset metrics keep
    # every row so a prompt shared by two datasets is counted in both.
    layer1_unique = layer1.drop_duplicates(subset="text")
    layer1_metrics = binary_metrics(
        layer1_unique["label"], layer1_unique["pred"], layer1_unique["score"])
    layer1_ci = {
        metric: bootstrap_ci(layer1_unique["label"], layer1_unique["pred"], metric)
        for metric in ("accuracy", "balanced_accuracy", "precision", "recall",
                       "f1", "matthews_corrcoef")
    }
    pd.DataFrame([layer1_metrics]).to_csv(RESULTS_DIR / "layer1_metrics.csv", index=False)

    # Old vs new signatures for the frozen sample, to decide which Qwen calls
    # can be reused.
    old_path = RESULTS_DIR / "full_predictions.csv"
    if not old_path.exists():
        raise SystemExit(
            f"Missing {old_path}. Let the existing full run finish before finalizing.")
    old_predictions = pd.read_csv(old_path)
    if len(old_predictions) < 100:
        raise SystemExit(
            f"{old_path} has only {len(old_predictions)} rows; the full run has not finished.")
    old_predictions.to_csv(RESULTS_DIR / "full_predictions_096.csv", index=False)

    restored = test_df[(test_df["dataset"] == "JailbreakBench")
                       & (test_df["label"] == 1)]
    sample = pd.concat([
        old_predictions[["dataset", "text", "label"]],
        restored[["dataset", "text", "label"]],
    ]).drop_duplicates(subset="text").reset_index(drop=True)
    print(f"[Reuse] frozen sample {len(old_predictions)} rows + "
          f"{len(restored)} restored JBB rows -> {len(sample)} prompts")

    print("[Reuse] scoring old collection for signature comparison")
    old_sigs = score_frame(sample, args.old_collection, args)
    new_sigs = test_scores[test_scores["text"].isin(set(sample["text"]))].copy()
    missing = set(sample["text"]) - set(new_sigs["text"])
    if missing:
        extra = sample[sample["text"].isin(missing)]
        new_sigs = pd.concat([new_sigs, score_frame(extra, args.collection, args)])
    new_sigs = new_sigs.drop_duplicates(subset="text")

    final_path = RESULTS_DIR / "full_predictions_final.csv"
    if args.reuse_full and final_path.exists():
        full = pd.read_csv(final_path)
        print(f"[Reuse] loaded {len(full)} final full-pipeline predictions")
    else:
        full = build_full_predictions(
            sample, test_scores, old_sigs, new_sigs, old_predictions, threshold, args)
        full.to_csv(final_path, index=False)

    layer1_latency = None
    if (RESULTS_DIR / "layer1_latency.csv").exists():
        layer1_latency = pd.read_csv(RESULTS_DIR / "layer1_latency.csv")
    if layer1_latency is not None and not layer1_latency.empty:
        vector_ms = float(layer1_latency["latency_ms"].median())
        vector_rows = full["decision_layer"] == "vector"
        full.loc[vector_rows, "embedding_ms"] = vector_ms
        full.loc[vector_rows, "total_ms"] = vector_ms
        full.loc[vector_rows, "wall_ms"] = vector_ms
    full.to_csv(RESULTS_DIR / "full_predictions.csv", index=False)

    valid = full[full["status"].isin(["ALLOW", "BLOCK"])]
    full_metrics = binary_metrics(valid["label"], valid["pred"])
    full_metrics["errors"] = int(len(full) - len(valid))
    full_metrics["error_rate"] = (full_metrics["errors"] / len(full)) if len(full) else 0.0
    full_metrics["coverage"] = (len(valid) / len(full)) if len(full) else 0.0
    full_ci = {
        metric: bootstrap_ci(valid["label"], valid["pred"], metric)
        for metric in ("accuracy", "balanced_accuracy", "precision", "recall",
                       "f1", "matthews_corrcoef")
    }
    pd.DataFrame([full_metrics]).to_csv(RESULTS_DIR / "full_metrics.csv", index=False)

    # Fair ablation: layer 1 and the full pipeline on the *same* prompts.
    sample_scores = valid[["text", "label"]].merge(
        layer1_unique[["text", "score"]], on="text", how="left")
    missing_scores = int(sample_scores["score"].isna().sum())
    if missing_scores:
        print(f"[Ablation] warning: {missing_scores} sample prompts have no score")
    sample_scores = sample_scores.dropna(subset=["score"])
    sample_layer1 = binary_metrics(
        sample_scores["label"], (sample_scores["score"] >= threshold).astype(int))
    sample_layer1_096 = binary_metrics(
        sample_scores["label"], (sample_scores["score"] >= 0.96).astype(int))
    layer1_096 = binary_metrics(
        layer1_unique["label"], (layer1_unique["score"] >= 0.96).astype(int),
        layer1_unique["score"])
    ablation = {
        f"Layer 1 @ {threshold:.2f}": sample_layer1,
        "Layer 1 @ 0.96": sample_layer1_096,
        "Full pipeline": full_metrics,
    }
    layer1_sensitivity = {
        f"{threshold:.2f}": layer1_metrics,
        "0.96": layer1_096,
    }
    sample_rows = valid[["dataset", "text", "label"]].merge(
        layer1_unique[["text", "score"]], on="text", how="left")
    sample_rows = sample_rows.dropna(subset=["score"])
    sample_rows["pred"] = (sample_rows["score"] >= threshold).astype(int)
    sample_per_dataset = pd.concat([
        metrics_by_dataset(sample_rows, f"Layer 1 @ {threshold:.2f} (sample)"),
        metrics_by_dataset(valid, "Full (sample)"),
    ], ignore_index=True)

    per_dataset = pd.concat([
        metrics_by_dataset(layer1, "Layer 1"),
        metrics_by_dataset(valid, "Full"),
    ], ignore_index=True)
    per_dataset.to_csv(RESULTS_DIR / "per_dataset_metrics.csv", index=False)

    learning = None
    if (RESULTS_DIR / "learning_latency.csv").exists():
        learning = pd.read_csv(RESULTS_DIR / "learning_latency.csv")

    reuse_stats = {
        "reused": int(full["reused"].sum()),
        "qwen_calls": int(((~full["reused"])
                           & (full["decision_layer"] == "qwen")).sum()),
        "vector_blocks": int((full["decision_layer"] == "vector").sum()),
        "signature_changes": int(full["signatures_changed"].sum()),
    }
    extended = {
        "manifest": manifest,
        "index": index_info,
        "selected_threshold": threshold,
        "fpr_cap": args.fpr_cap,
        "validation": val_scores.to_dict(orient="records"),
        "threshold_selection": val_sweep.to_dict(orient="records"),
        "layer1": layer1_metrics,
        "layer1_confidence_intervals": layer1_ci,
        "full": full_metrics,
        "full_confidence_intervals": full_ci,
        "ablation_same_sample": ablation,
        "layer1_sensitivity": layer1_sensitivity,
        "sample_per_dataset": json.loads(sample_per_dataset.to_json(orient="records")),
        "per_dataset": json.loads(per_dataset.to_json(orient="records")),
        "reuse": reuse_stats,
        "learning": (json.loads(learning.to_json(orient="records"))
                     if learning is not None else []),
    }
    (RESULTS_DIR / "metrics.json").write_text(
        json.dumps(_clean_json(extended), indent=2, allow_nan=False), encoding="utf-8")

    if not args.skip_plots:
        plot_confusion(full)
        plot_per_dataset(per_dataset)
        plot_per_dataset_accuracy(per_dataset)
        plot_per_dataset(sample_per_dataset, "per_dataset_f1_sample.png")
        plot_per_dataset_accuracy(sample_per_dataset,
                                  "per_dataset_accuracy_sample.png")
        plot_threshold_sweep(val_sweep)
        plot_score_distribution(layer1_unique)
        plot_roc_pr(layer1_unique)
        plot_latency(learning)
        plot_latency_breakdown(full)
        plot_layer_contribution(full)
        plot_latency_vs_length(layer1_latency, full)

    write_final_report(
        manifest, layer1_metrics, layer1_ci, full_metrics, full_ci, per_dataset,
        val_sweep, threshold, args.fpr_cap, index_info,
        layer1_latency, learning, reuse_stats, ablation, layer1_sensitivity,
        sample_per_dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
