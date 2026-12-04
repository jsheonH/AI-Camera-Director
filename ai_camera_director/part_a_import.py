"""Import a frozen Part A pilot session into Part C's local storage."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from PIL import Image

from schemas import Candidate, Pair


def _records(path):
    return {
        record["pair_id"]: record
        for line in Path(path).read_text().splitlines()
        if line.strip()
        for record in [json.loads(line)]
    }


def import_part_a_session(storage, repo_root, session_name="p01"):
    """Import one session after Part A's render images have been rebuilt.

    Returns a status dict and never partially imports a session.
    """
    repo_root = Path(repo_root).resolve()
    render_root = repo_root / 'data'
    if not (render_root / 'render').exists() and (repo_root / 'cloud_pairs' / 'render').exists():
        render_root = repo_root / 'cloud_pairs'
    session_path = repo_root / "sessions_pilot" / f"{session_name}.json"
    if not session_path.is_file():
        return {"status": "unavailable", "reason": f"Missing {session_path}"}
    session = json.loads(session_path.read_text())
    pool = {
        **_records(repo_root / "data" / "pairs_color.jsonl"),
        **_records(repo_root / "data" / "pairs_composition.jsonl"),
    }
    trials = [trial for block in session["blocks"] for trial in block["trials"]]
    selected = [pool[trial["pair_id"]] for trial in trials]
    required = {
        render_root / side["image"]
        for record in selected
        for side in (record["a"], record["b"])
    }
    missing = [path for path in required if not path.is_file()]
    if missing:
        return {
            "status": "render-required",
            "reason": "Part A pair metadata is present, but rendered pair images must be rebuilt.",
            "missing_count": len(missing),
        }
    if storage.pairs():
        official = all(pair.pair_id.startswith("part-a:") for pair in storage.pairs())
        return {
            "status": "ready" if official else "occupied",
            "reason": "The local database already contains a pair set.",
        }
    candidates = {}
    pairs = []
    for record in selected:
        candidate_ids = []
        for side_name in ("a", "b"):
            side = record[side_name]
            candidate_id = f"part-a:{record['pair_id']}:{side_name}"
            image_path = (render_root / side["image"]).resolve()
            with Image.open(image_path) as image:
                width, height = image.size
            normalized_box = side.get("subject_box_in_crop")
            subject_box = (
                [
                    normalized_box[0] * width,
                    normalized_box[1] * height,
                    normalized_box[2] * width,
                    normalized_box[3] * height,
                ]
                if normalized_box is not None
                else None
            )
            params = {key: value for key, value in side.items() if key != "image"}
            candidates[candidate_id] = Candidate(
                candidate_id,
                record["photo_id"],
                record["task"],
                str(image_path),
                params,
                subject_box,
            )
            candidate_ids.append(candidate_id)
        pairs.append(
            Pair(
                f"part-a:{record['pair_id']}",
                record["task"],
                candidate_ids[0],
                candidate_ids[1],
                record["split"],
            )
        )
    for candidate in candidates.values():
        storage.put_candidate(candidate)
    for pair in pairs:
        storage.put_pair(pair)
    return {
        "status": "imported",
        "session": session_name,
        "pairs": len(pairs),
        "candidates": len(candidates),
    }


def part_a_response_csv(storage, user_id):
    """Export training choices in Part A's response schema."""
    rows = []
    for trial, choice in enumerate(storage.choices(user_id), start=1):
        if not choice["pair_id"].startswith("part-a:"):
            continue
        pair = next(pair for pair in storage.pairs() if pair.pair_id == choice["pair_id"])
        shown_left = "a" if choice["left_id"] == pair.candidate_a else "b"
        if choice["winner"] is None:
            selected = ""
        else:
            selected = "a" if choice["winner"] == pair.candidate_a else "b"
        rows.append(
            {
                "user_id": user_id,
                "trial": trial,
                "pair_id": choice["pair_id"].removeprefix("part-a:"),
                "shown_left": shown_left,
                "choice": selected,
                "rt_ms": choice.get("rt_ms") or "",
                "timestamp": choice["timestamp"],
            }
        )
    output = io.StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=[
            "user_id",
            "trial",
            "pair_id",
            "shown_left",
            "choice",
            "rt_ms",
            "timestamp",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()
