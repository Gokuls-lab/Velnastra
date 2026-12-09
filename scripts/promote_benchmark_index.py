#!/usr/bin/env python3
"""Promote the held-out training-only benchmark collection to production.

This copies vectors and payloads from the clean benchmark collection into the
production collection while preserving existing `dynamic_learning` points. It
also snapshots the old production collection before replacing it.

Usage:
    ./run_benchmark.sh --skip-layer1 --skip-full --skip-plots  # ensure bench exists
    ~/.global_pyenv/bin/python -m scripts.promote_benchmark_index
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams,
)

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "data" / "ingestion_state.json"


def scroll_all(client: QdrantClient, collection: str, query_filter=None):
    offset = None
    while True:
        records, offset = client.scroll(
            collection_name=collection, limit=256, offset=offset,
            with_payload=True, with_vectors=True, scroll_filter=query_filter,
        )
        for record in records:
            yield record
        if offset is None:
            break


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="prompt_firewall_bench")
    parser.add_argument("--target", default="prompt_firewall")
    parser.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    parser.add_argument("--no-backup", action="store_true")
    args = parser.parse_args(argv)

    client = QdrantClient(args.qdrant_url, timeout=60)
    if not client.collection_exists(args.source):
        raise SystemExit(f"Source collection {args.source!r} does not exist")
    source_count = client.get_collection(args.source).points_count
    if source_count == 0:
        raise SystemExit("Source collection is empty")

    dynamic = []
    if client.collection_exists(args.target):
        if not args.no_backup:
            snapshot = client.create_snapshot(collection_name=args.target)
            print(f"[Backup] {args.target} snapshot: {snapshot.name}")
        dynamic_filter = Filter(must=[FieldCondition(
            key="source", match=MatchValue(value="dynamic_learning"))])
        dynamic = list(scroll_all(client, args.target, dynamic_filter))
        print(f"[Promote] Preserving {len(dynamic)} dynamic_learning points")
        client.delete_collection(args.target)

    client.create_collection(
        collection_name=args.target,
        vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
    )

    copied = 0
    source_ids = set()
    batch = []
    for record in scroll_all(client, args.source):
        source_ids.add(str(record.id))
        batch.append(PointStruct(id=record.id, vector=record.vector,
                                 payload=record.payload or {}))
        if len(batch) >= 256:
            client.upsert(collection_name=args.target, wait=False, points=batch)
            copied += len(batch)
            batch = []
            print(f"[Promote] {copied}/{source_count}")
    if batch:
        client.upsert(collection_name=args.target, wait=True, points=batch)
        copied += len(batch)

    for record in dynamic:
        if str(record.id) not in source_ids:
            client.upsert(
                collection_name=args.target, wait=True,
                points=[PointStruct(id=record.id, vector=record.vector,
                                    payload=record.payload or {})],
            )

    final_count = client.get_collection(args.target).points_count
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps({"complete": True, "prompts": copied}),
                     encoding="utf-8")
    print(f"[Promote] {args.target}: {final_count} points "
          f"({copied} train-only + {len(dynamic)} preserved dynamic)")
    print(f"[Promote] Updated {STATE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
