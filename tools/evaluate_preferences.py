"""Train Part B's preference ranker on Part A's pair pool and answers, and measure how well it predicts.

For every person and task (framing / color) this computes B's features for both sides of each
answered pair (composition features use the pair's subject box, so no detector is involved), then
runs leave-one-photo-out: train on the person's answers about all other photos, predict their
answers about the left-out photo. Accuracy is compared across:
  personal   B's Bradley-Terry ranker trained on this person's answers (generic prior)
  generic    B's fixed generic rule (rule of thirds, avoid clipping), no training
  others     one ranker trained on everyone else's answers (other photos only): is a *personal*
             model better than a shared one?
  majority   other people's answer on the very same pair, where available
Accuracy is the share of answers predicted correctly (chance = 50%), with a 95% Wilson interval.
Also printed: agreement between people on pairs both answered, and B's explanation sentences for a
model trained on all of each person's answers. Answers on test-split photos, if any, are scored by
a model trained on training photos only.

Answers come from Part A response CSVs (user_id, pair_id, choice, ...) and/or the app's database
(profiles' choices on imported Part A pairs). A CSV can be limited to one task with a suffix,
e.g. responses_p01.csv:color.

Runs in the app's environment, from the repo root:
  uv run --no-project --python 3.12 --with-requirements ai_camera_director/requirements.txt \\
      python tools/evaluate_preferences.py --responses responses/study/*.csv \\
      --app-db ai_camera_director/data/director.sqlite3 --profiles joseph test1
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from part_b.model_api import (  # noqa: E402
    GenericRanker, PreferenceRanker, color_features, composition_features, explain_preferences)

TASKS = ("composition", "color")
EVALUATION_FIELDS = [
    "user", "task", "answers", "photos", "explanation",
    *[
        f"{name}_{suffix}"
        for name in ("personal", "generic", "others", "majority", "test photos")
        for suffix in ("n", "acc", "ci")
    ],
]


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def load_pool(data: Path) -> dict[str, dict]:
    pool = {}
    for task in TASKS:
        for line in open(data / f"pairs_{task}.jsonl", encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                pool[r["pair_id"]] = r
    return pool


def answers_from_csv(spec: str):
    path, task = spec, None
    head, _, tail = spec.rpartition(":")
    if head and tail in TASKS:
        path, task = head, tail
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r.get("choice") in ("a", "b"):
            yield {"user": r["user_id"], "pair_id": r["pair_id"], "choice": r["choice"], "task_only": task,
                   "source": Path(path).name}


def answers_from_app(db: Path, profiles: list[str]):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)  # read-only: the app's data is not touched
    for user, pair_id, winner in con.execute(
            "SELECT user_id, pair_id, winner FROM choices WHERE pair_id LIKE 'part-a:%' AND winner IS NOT NULL"):
        if not profiles or user in profiles:
            yield {"user": f"app:{user}", "pair_id": pair_id.removeprefix("part-a:"), "choice": winner[-1],
                   "task_only": None, "source": db.name}
    con.close()


class Features:
    def __init__(self, data: Path):
        self.data, self.cache = data, {}

    def __call__(self, task: str, side: dict) -> np.ndarray:
        key = (task, side["image"])
        if key not in self.cache:
            path = str(self.data / side["image"])
            if task == "composition":
                self.cache[key] = composition_features(path, box=side["subject_box_in_crop"])[0]
            else:
                self.cache[key] = color_features(path)[0]
        return self.cache[key]


def predict(ranker, fa, fb) -> np.ndarray:
    """1 if side a is predicted, 0 if b, 0.5 for a tie."""
    diff = ranker.score(fa) - ranker.score(fb)
    return np.where(diff > 0, 1.0, np.where(diff < 0, 0.0, 0.5))


def correct(prediction: np.ndarray, y: np.ndarray) -> float:
    """Number of correct predictions; a tie counts as half."""
    return float(np.where(prediction == 0.5, 0.5, prediction == y).sum())


def fit(task, rows, C):
    return PreferenceRanker(task, C=C).fit([r["fa"] for r in rows], [r["fb"] for r in rows], [r["y"] for r in rows])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--responses", nargs="*", default=[], help="Part A response CSVs (optional :color / :composition)")
    ap.add_argument("--app-db", type=Path, help="the app's director.sqlite3 (read-only)")
    ap.add_argument("--profiles", nargs="*", default=[], help="app profiles to include (default: all)")
    ap.add_argument("--data", type=Path, default=REPO / "data", help="pair pool folder with render/")
    ap.add_argument("--C", type=float, default=1.0, help="regularization strength of the ranker")
    ap.add_argument("--out", type=Path, default=REPO / "analysis" / "preference_eval.csv")
    args = ap.parse_args()

    pool = load_pool(args.data)
    raw = [a for spec in args.responses for a in answers_from_csv(spec)]
    if args.app_db:
        raw += list(answers_from_app(args.app_db, args.profiles))
    feats = Features(args.data)
    rows = defaultdict(list)  # (user, task) -> rows, first answer per pair only (repeats are for consistency)
    seen, skipped = set(), defaultdict(int)
    for a in raw:
        pair_task = "composition" if a["pair_id"].startswith("comp__") else "color"
        if a["task_only"] and pair_task != a["task_only"]:
            skipped[f"{pair_task} answers excluded by :{a['task_only']}"] += 1
            continue
        rec = pool.get(a["pair_id"])
        if rec is None:
            skipped["pair not in the current pool"] += 1
            continue
        key = (a["user"], a["pair_id"])
        if key in seen:
            continue
        seen.add(key)
        task = rec["task"]
        rows[(a["user"], task)].append({
            "user": a["user"], "pair_id": a["pair_id"], "photo": rec["photo_id"], "split": rec["split"],
            "fa": feats(task, rec["a"]), "fb": feats(task, rec["b"]), "y": 1 if a["choice"] == "a" else 0})
    if skipped:
        print("skipped answers: " + ", ".join(f"{n} ({why})" for why, n in skipped.items()))

    by_pair = defaultdict(dict)  # pair_id -> user -> y
    for (user, task), rs in rows.items():
        for r in rs:
            by_pair[r["pair_id"]][user] = r["y"]

    table = []
    for (user, task), rs in sorted(rows.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        train_rows = [r for r in rs if r["split"] == "train"]
        others = [r for (u, t), o in rows.items() if t == task and u != user for r in o if r["split"] == "train"]
        hits = defaultdict(float)
        counts = defaultdict(int)
        for photo in sorted({r["photo"] for r in train_rows}):
            test = [r for r in train_rows if r["photo"] == photo]
            fa, fb = np.array([r["fa"] for r in test]), np.array([r["fb"] for r in test])
            y = np.array([r["y"] for r in test])
            models = {"personal": fit(task, [r for r in train_rows if r["photo"] != photo], args.C),
                      "generic": GenericRanker(task)}
            rest = [r for r in others if r["photo"] != photo]
            if len(rest) >= 6:
                models["others"] = fit(task, rest, args.C)
            for name, m in models.items():
                hits[name] += correct(predict(m, fa, fb), y)
                counts[name] += len(test)
            for r in test:  # majority of other people on the same pair
                votes = [v for u, v in by_pair[r["pair_id"]].items() if u != user]
                if votes and sum(votes) * 2 != len(votes):
                    hits["majority"] += float((sum(votes) * 2 > len(votes)) == bool(r["y"]))
                    counts["majority"] += 1
        test_rows = [r for r in rs if r["split"] == "test"]
        if test_rows and len(train_rows) >= 6:  # held-out photos: train on training photos only
            m = fit(task, train_rows, args.C)
            p = predict(m, np.array([r["fa"] for r in test_rows]), np.array([r["fb"] for r in test_rows]))
            hits["test photos"] = correct(p, np.array([r["y"] for r in test_rows]))
            counts["test photos"] = len(test_rows)
        full = fit(task, train_rows, args.C) if len(train_rows) >= 6 else PreferenceRanker(task)
        row = {"user": user, "task": task, "answers": len(rs), "photos": len({r["photo"] for r in rs}),
               "explanation": " ".join(explain_preferences(full))}
        for name in ("personal", "generic", "others", "majority", "test photos"):
            n = counts.get(name, 0)
            acc = hits[name] / n if n else float("nan")
            lo, hi = wilson(hits[name], n)
            row[f"{name}_n"], row[f"{name}_acc"] = n, round(acc, 3) if n else ""
            row[f"{name}_ci"] = f"{lo:.2f}-{hi:.2f}" if n else ""
        table.append(row)

    print(f"\nLeave-one-photo-out accuracy (share of answers predicted; chance = 0.50; 95% interval)")
    print(f"{'person':<14}{'task':<13}{'answers':>8}   {'personal':<18}{'generic':<18}{'others':<18}{'majority':<18}")
    for r in table:
        cells = []
        for name in ("personal", "generic", "others", "majority"):
            cells.append(f"{r[f'{name}_acc']:.2f} ({r[f'{name}_ci']})" if r[f"{name}_n"] else "-")
        print(f"{r['user']:<14}{r['task']:<13}{r['answers']:>8}   " + "".join(f"{c:<18}" for c in cells))
    for r in table:
        print(f"  {r['user']} · {r['task']}: {r['explanation']}")

    print("\nAgreement between people on pairs both answered")
    users = sorted({u for u, _ in rows})
    for task in TASKS:
        for i, u in enumerate(users):
            for v in users[i + 1:]:
                shared = [p for p, d in by_pair.items() if u in d and v in d and pool[p]["task"] == task]
                if shared:
                    k = sum(by_pair[p][u] == by_pair[p][v] for p in shared)
                    lo, hi = wilson(k, len(shared))
                    print(f"  {task:<12} {u} vs {v}: {k}/{len(shared)} = {k / len(shared):.2f} ({lo:.2f}-{hi:.2f})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EVALUATION_FIELDS)
        w.writeheader()
        w.writerows(table)
    if not table:
        print("\nNo usable answers were found; wrote an empty evaluation table.")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
