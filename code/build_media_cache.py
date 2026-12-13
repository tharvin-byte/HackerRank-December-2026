"""Stage 0: One-time per-campaign side-by-side segment-aligned media indexer.

Groups each campaign's 2-5 creative assets (.jpg / .mp4) into ONE multimodal Gemini
call (~25-29 calls total for all 80 assets instead of 80 calls), with automatic
single-file fallback if a campaign batch fails parsing.

For every .mp4, queries video_segment_metrics.sqlite to supply exact millisecond
timestamp windows so every measured window receives an explicit visual, verbatim
on-screen text, and audio description.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from llm_client import GeminiStructuredClient


CACHE_SCHEMA_VERSION = "v1"


class VideoSegmentDescription(BaseModel):
    start_ms: int
    end_ms: int
    timestamp_label: str = Field(description="Human-readable range like 00:03–00:04")
    visual_scene: str = Field(description="Exact objects, people, UI screens, actions, colors shown")
    verbatim_on_screen_text: List[str] = Field(default_factory=list)
    audio_or_narration: str = Field(default="")
    shows_product_demo_or_cta: bool = False


class MediaIndexEntry(BaseModel):
    media_path: str = Field(description="Exact media_path string copied from the manifest")
    media_type: str = Field(description="'image' or 'video'")
    summary: str = Field(description="Concise factual summary of what viewers see and hear")
    language: str = Field(description="Primary language of on-screen text and audio, e.g. en, es, ko, vi, te")
    verbatim_on_screen_text: List[str] = Field(default_factory=list)
    objects_colors_and_counts: List[str] = Field(
        default_factory=list,
        description="Specific visual details: object counts (e.g. 1 cup vs 2 cups), product/SKU colorways, contrasting logos, UI elements, differences vs sibling ads",
    )
    brand_store_or_location_mentions: List[str] = Field(default_factory=list)
    offer_or_cta_visual: str = Field(default="")
    background_and_framing: str = Field(default="")
    spoken_audio_transcript: str = Field(default="")
    segments: List[VideoSegmentDescription] = Field(default_factory=list)


class CampaignMediaBatchOutput(BaseModel):
    entries: List[MediaIndexEntry]


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _fmt_ms(ms: int) -> str:
    sec = ms / 1000.0
    mins = int(sec // 60)
    rem = sec - mins * 60
    if abs(rem - round(rem)) < 0.05:
        return f"{mins:02d}:{int(round(rem)):02d}"
    return f"{mins:02d}:{rem:04.1f}"


def collect_media_and_video_windows(
    dataset_dir: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[Tuple[int, int]]]]:
    """Collect every unique media_path from ads.sqlite and all video segment windows per media_path."""
    ads_conn = sqlite3.connect(f"file:{os.path.join(dataset_dir, 'ads.sqlite')}?mode=ro", uri=True)
    ads_conn.row_factory = sqlite3.Row
    ads_rows = [
        dict(r)
        for r in ads_conn.execute(
            "SELECT * FROM ads WHERE media_path != '' ORDER BY campaign_id, media_path, ad_id"
        ).fetchall()
    ]
    ads_conn.close()

    by_media: Dict[str, Dict[str, Any]] = {}
    ad_to_media: Dict[str, str] = {}
    for a in ads_rows:
        mp = a["media_path"]
        ad_to_media[a["ad_id"]] = mp
        if mp not in by_media:
            by_media[mp] = {
                "media_path": mp,
                "campaign_id": a["campaign_id"],
                "brand": a["brand"],
                "ad_ids": [],
                "ad_sources": set(),
            }
        by_media[mp]["ad_ids"].append(a["ad_id"])
        by_media[mp]["ad_sources"].add(a["ad_source"])

    d_conn = sqlite3.connect(f"file:{os.path.join(dataset_dir, 'delivery_report.sqlite')}?mode=ro", uri=True)
    deliv_to_ad = dict(d_conn.execute("SELECT delivery_id, ad_id FROM delivery_report").fetchall())
    d_conn.close()

    v_conn = sqlite3.connect(f"file:{os.path.join(dataset_dir, 'video_segment_metrics.sqlite')}?mode=ro", uri=True)
    windows_by_media: Dict[str, set] = {}
    for did, s_ms, e_ms in v_conn.execute(
        "SELECT delivery_id, segment_start_ms, segment_end_ms FROM video_segment_metrics"
    ).fetchall():
        aid = deliv_to_ad.get(did)
        mp = ad_to_media.get(aid) if aid else None
        if mp:
            windows_by_media.setdefault(mp, set()).add((int(s_ms), int(e_ms)))
    v_conn.close()

    items = []
    for mp, info in sorted(by_media.items(), key=lambda kv: (kv[1]["campaign_id"], kv[0])):
        info["ad_sources"] = sorted(info["ad_sources"])
        items.append(info)
    sorted_windows = {mp: sorted(ws) for mp, ws in windows_by_media.items()}
    return items, sorted_windows


def load_media_cache(cache_path: str) -> Dict[str, Any]:
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)
    return {"schema_version": CACHE_SCHEMA_VERSION, "entries": {}, "usage": []}


def save_media_cache(cache_path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp = cache_path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, cache_path)


def build_media_cache(
    dataset_dir: str,
    cache_path: str,
    client: Optional[GeminiStructuredClient] = None,
    only_media_paths: Optional[List[str]] = None,
    force: bool = False,
    max_files_per_batch: int = 5,
) -> Dict[str, Any]:
    """Index missing media files in per-campaign side-by-side batches (~25 calls total)."""
    cache = load_media_cache(cache_path)
    if cache.get("schema_version") != CACHE_SCHEMA_VERSION:
        cache = {"schema_version": CACHE_SCHEMA_VERSION, "entries": {}, "usage": []}

    items, windows_by_media = collect_media_and_video_windows(dataset_dir)
    if only_media_paths is not None:
        allow = set(only_media_paths)
        items = [it for it in items if it["media_path"] in allow]

    pending: List[Tuple[Dict[str, Any], str, str]] = []
    for it in items:
        mp = it["media_path"]
        abs_path = os.path.join(dataset_dir, mp)
        if not os.path.exists(abs_path):
            continue
        sha = _file_sha256(abs_path)
        existing = cache["entries"].get(mp)
        if not force and existing and existing.get("file_sha256") == sha:
            continue
        pending.append((it, abs_path, sha))

    if not pending:
        return cache

    if client is None:
        repo_root = os.path.dirname(dataset_dir)
        client = GeminiStructuredClient(repo_root=repo_root)

    # Group pending files by campaign_id so sibling variants are compared side-by-side!
    by_camp: Dict[str, List[Tuple[Dict[str, Any], str, str]]] = {}
    for task in pending:
        by_camp.setdefault(task[0]["campaign_id"], []).append(task)

    batches: List[Tuple[str, List[Tuple[Dict[str, Any], str, str]]]] = []
    for cid, tasks in sorted(by_camp.items()):
        for i in range(0, len(tasks), max_files_per_batch):
            batches.append((cid, tasks[i : i + max_files_per_batch]))

    system_prompt = (
        "You are a precise creative analyst indexing advertising images and videos for a "
        "marketing analytics database. You will receive 1 to 5 media files from the same "
        "campaign in exact order. Return ONE MediaIndexEntry per attached file, copying its "
        "exact `media_path` from the manifest.\n"
        "Report ONLY what is directly visible or audible:\n"
        "- Exact object counts (e.g. 1 cup vs 2 cups), product/SKU colorways (e.g. white upper "
        "with contrasting logo vs all-black), and explicit visual differences between sibling ads.\n"
        "- Every line of verbatim on-screen text, language, city/store/brand mentions, offer/CTA.\n"
        "- For videos, describe EVERY measured timestamp window listed in `measured_windows` "
        "with exact start_ms, end_ms, and timestamp_label.\n"
        "Never guess or invent text not shown."
    )

    def _run_batch(batch_tasks: List[Tuple[Dict[str, Any], str, str]]) -> Tuple[Dict[str, MediaIndexEntry], Dict[str, Any]]:
        manifest = []
        paths = []
        for idx, (it, abs_path, _sha) in enumerate(batch_tasks, start=1):
            mp = it["media_path"]
            is_video = mp.lower().endswith(".mp4")
            wins = windows_by_media.get(mp, [])
            manifest.append(
                {
                    "attached_order": idx,
                    "media_path": mp,
                    "brand": it["brand"],
                    "ad_ids": it["ad_ids"],
                    "type": "video" if is_video else "image",
                    "measured_windows": [
                        {"start_ms": s, "end_ms": e, "timestamp_label": f"{_fmt_ms(s)}–{_fmt_ms(e)}"}
                        for s, e in wins
                    ],
                }
            )
            paths.append(abs_path)

        prompt = (
            "Analyze each attached media file in order and return `entries` containing one "
            "MediaIndexEntry per file (matching `media_path` verbatim):\n"
            + json.dumps(manifest, ensure_ascii=False, indent=2)
        )
        parsed, usage = client.generate_structured(
            stage="media_index_batch",
            system_instruction=system_prompt,
            user_prompt=prompt,
            response_schema=CampaignMediaBatchOutput,
            media_paths=paths,
            temperature=0.0,
        )
        mapped: Dict[str, MediaIndexEntry] = {}
        expected_paths = [t[0]["media_path"] for t in batch_tasks]
        for i, entry in enumerate(parsed.entries):
            if entry.media_path in expected_paths:
                mapped[entry.media_path] = entry
            elif i < len(expected_paths) and expected_paths[i] not in mapped:
                entry.media_path = expected_paths[i]
                mapped[expected_paths[i]] = entry
        return mapped, usage.to_dict()

    for b_idx, (cid, batch_tasks) in enumerate(batches, start=1):
        try:
            mapped, usage_d = _run_batch(batch_tasks)
            cache["usage"].append(usage_d)
        except Exception as exc:
            print(f"  [batch {b_idx}/{len(batches)} {cid}] batch failed ({exc}); falling back per-file", flush=True)
            mapped = {}

        # Save all succeeded entries; fallback 1-by-1 for any missing file
        for it, abs_path, sha in batch_tasks:
            mp = it["media_path"]
            entry_obj = mapped.get(mp)
            if entry_obj is None:
                single_map, single_u = _run_batch([(it, abs_path, sha)])
                cache["usage"].append(single_u)
                entry_obj = single_map[mp]
            cache["entries"][mp] = {
                "media_path": mp,
                "file_sha256": sha,
                "brand": it["brand"],
                "ad_ids": it["ad_ids"],
                "analysis": entry_obj.model_dump(),
            }
        save_media_cache(cache_path, cache)
        print(
            f"  [media batch {b_idx}/{len(batches)}] {cid}: indexed {len(batch_tasks)} files "
            f"(total cached: {len(cache['entries'])})",
            flush=True,
        )

    return cache


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ds = os.path.join(root, "dataset")
    cp = os.path.join(root, "code", "cache", "media_cache.json")
    build_media_cache(ds, cp)
    print("Media cache up to date at:", cp)
