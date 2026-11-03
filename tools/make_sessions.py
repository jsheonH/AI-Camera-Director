# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Build per-user A/B session lists from the frozen pair pool (data/pairs_*.jsonl).

Each standard session has, per task (color, composition):
  - --n pairs (default 40) from TRAIN photos only, balanced across factors (exposure, contrast, ...
    / zoom, shift_x, shift_y) and spread over template types and photos, with at most
    --max-per-scene (2) pairs from any one photo;
  - of those, the first --core (10) are a shared core that every user answers (inter-user
    agreement); the rest are spread over the pool so users see different pairs;
  - plus --repeats (2) of the user's pairs shown again later in the block with left/right swapped
    (self-consistency).
Dense sessions get --dense-n (100) pairs per task for the active-learning simulation; the per-photo
cap is raised only as far as needed.

Left/right placement is random per trial; which task comes first alternates between users.
Test-split photos are never used: they are held out for evaluation.

Output (--out, default sessions/): <user_id>.json per user, index.csv, manifest.json.
Image paths in a session are relative to the data folder. The UI shows trials in order and logs
one row per trial:
  user_id, trial, pair_id, shown_left (a|b), choice (a|b), rt_ms, timestamp

Usage
  uv run tools/make_sessions.py                                        # u01-u10 + dense d01-d02
  uv run tools/make_sessions.py --n-users 2 --n-dense 0 --prefix p --out sessions_pilot
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

TASKS = ("color", "composition")
RESPONSE_FIELDS = ["user_id", "trial", "pair_id", "shown_left", "choice", "rt_ms", "timestamp"]
MIN_REPEAT_GAP = 8  # trials between a pair and its repeat


def load_pool(data: Path):
    pool, sha = {}, {}
    for t in TASKS:
        raw = (data / f"pairs_{t}.jsonl").read_bytes()
        sha[t] = hashlib.sha1(raw).hexdigest()
        pool[t] = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    return pool, sha


def scene_cap(n: int, pairs: list[dict], minimum: int) -> int:
    """Smallest per-photo cap >= minimum that leaves at least n pairs available."""
    per_scene = Counter(p["photo_id"] for p in pairs)
    cap = minimum
    while sum(min(cap, c) for c in per_scene.values()) < n and cap < max(per_scene.values(), default=0):
        cap += 1
    return cap


def quotas(total: int, factors: list[str], available: dict[str, int]) -> dict[str, int]:
    """Split total as evenly as possible over factors, never above what a factor has."""
    q = dict.fromkeys(factors, 0)
    while total > 0:
        open_f = [f for f in factors if q[f] < available[f]]
        if not open_f:
            break
        for f in open_f:
            if total == 0:
                break
            q[f] += 1
            total -= 1
    return q


def select(cands, n_more, cap, rng, global_use, chosen, scene_use, template_use):
    """Greedily add n_more pairs to chosen: per-factor quotas first, then least-used template type,
    least-used photo (for this user), least-used pair (across users), random tie-break."""
    factors = sorted({p["factor"] for p in cands})
    ids = {p["pair_id"] for p in chosen}
    have = Counter(p["factor"] for p in chosen)
    avail = {f: have[f] + sum(1 for p in cands if p["factor"] == f and p["pair_id"] not in ids) for f in factors}
    target = len(chosen) + n_more
    q = quotas(target, factors, avail)
    jitter = {p["pair_id"]: rng.random() for p in cands}

    def pick(factor=None) -> bool:
        options = [p for p in cands if p["pair_id"] not in ids and scene_use[p["photo_id"]] < cap
                   and (factor is None or p["factor"] == factor)]
        if not options:
            return False
        best = min(options, key=lambda p: (template_use[p["template_id"]], scene_use[p["photo_id"]],
                                           global_use[p["pair_id"]], jitter[p["pair_id"]]))
        chosen.append(best)
        ids.add(best["pair_id"])
        scene_use[best["photo_id"]] += 1
        template_use[best["template_id"]] += 1
        return True

    for f in factors:
        for _ in range(q[f] - have[f]):
            if not pick(f):
                break
    while len(chosen) < target and pick():  # fill any shortfall from other factors
        pass
    return chosen


def order_block(chosen, rng, n_repeats):
    """Shuffle (no photo twice in a row), then insert repeats in the later part with sides flipped."""
    base = chosen[:]
    rng.shuffle(base)
    for i in range(1, len(base)):
        if base[i]["photo_id"] == base[i - 1]["photo_id"]:
            for j in range(i + 1, len(base)):
                if base[j]["photo_id"] != base[i - 1]["photo_id"]:
                    base[i], base[j] = base[j], base[i]
                    break
    trials = [{"pair": p, "shown_left": rng.choice("ab"), "repeat_of": None} for p in base]
    L = len(trials)
    eligible = [i for i in range(L) if i + MIN_REPEAT_GAP <= L]
    inserts: dict[int, list[dict]] = {}
    for i in rng.sample(eligible, min(n_repeats, len(eligible))):
        k = rng.randint(max(i + MIN_REPEAT_GAP, int(0.6 * L)), L)  # insert before base index k
        orig = trials[i]
        inserts.setdefault(k, []).append({"pair": orig["pair"], "shown_left": "b" if orig["shown_left"] == "a" else "a",
                                          "repeat_of": orig})
    out = []
    for k in range(L + 1):
        out.extend(inserts.get(k, []))
        if k < L:
            out.append(trials[k])
    return out


def build_session(user, index, n, n_core, n_repeats, cores, train, caps, global_use, seed):
    rng = random.Random(f"{seed}-{user}")
    tasks = TASKS if index % 2 == 0 else TASKS[::-1]
    blocks, trial_no = [], 0
    for task in tasks:
        chosen = list(cores[task][:min(n_core, n)])
        scene_use = Counter(p["photo_id"] for p in chosen)
        template_use = Counter(p["template_id"] for p in chosen)
        select(train[task], n - len(chosen), caps[task][n], rng, global_use[task], chosen, scene_use, template_use)
        for p in chosen[len(cores[task][:n_core]):]:
            global_use[task][p["pair_id"]] += 1
        core_ids = {p["pair_id"] for p in cores[task][:n_core]}
        rows = []
        for t in order_block(chosen, rng, n_repeats):
            trial_no += 1
            t["trial"] = trial_no
            p, left = t["pair"], t["shown_left"]
            rows.append({"trial": trial_no, "task": task, "pair_id": p["pair_id"], "photo_id": p["photo_id"],
                         "factor": p["factor"], "template_id": p["template_id"],
                         "left": p[left]["image"], "right": p["b" if left == "a" else "a"]["image"],
                         "shown_left": left, "core": p["pair_id"] in core_ids,
                         "repeat_of": t["repeat_of"]["trial"] if t["repeat_of"] else None})
        blocks.append({"task": task, "trials": rows})
    return blocks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"), help="pair pool folder (default data/)")
    ap.add_argument("--out", type=Path, default=Path("sessions"))
    ap.add_argument("--n-users", type=int, default=10)
    ap.add_argument("--prefix", default="u", help="user id prefix (default u -> u01, u02, ...)")
    ap.add_argument("--n-dense", type=int, default=2, help="dense users d01.. (default 2)")
    ap.add_argument("--n", type=int, default=40, help="pairs per task per standard user (default 40)")
    ap.add_argument("--dense-n", type=int, default=100, help="pairs per task per dense user (default 100)")
    ap.add_argument("--core", type=int, default=10, help="shared core pairs per task (default 10)")
    ap.add_argument("--repeats", type=int, default=2, help="repeated pairs per task (default 2)")
    ap.add_argument("--max-per-scene", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="replace existing session files")
    args = ap.parse_args()

    if not all((args.data / f"pairs_{t}.jsonl").is_file() for t in TASKS):
        sys.exit(f"no pair pool in {args.data}; run make_pairs.py first")
    if args.out.is_dir() and any(args.out.glob("*.json")):
        if not args.force:
            sys.exit(f"{args.out} already has sessions. Sessions already handed out must not change; "
                     "pass --force to replace them, or use a different --out.")
        for f in [*args.out.glob("*.json"), args.out / "index.csv"]:
            f.unlink(missing_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    pool, sha = load_pool(args.data)
    train = {t: [p for p in pool[t] if p["split"] == "train"] for t in TASKS}
    sizes = {args.n, args.dense_n}
    caps = {t: {n: scene_cap(n, train[t], args.max_per_scene) for n in sizes} for t in TASKS}
    cores = {t: select(train[t], args.core, args.max_per_scene, random.Random(f"{args.seed}-core-{t}"),
                       Counter(), [], Counter(), Counter()) for t in TASKS}
    global_use = {t: Counter() for t in TASKS}

    users = [(f"{args.prefix}{i:02d}", "standard", args.n) for i in range(1, args.n_users + 1)]
    users += [(f"d{i:02d}", "dense", args.dense_n) for i in range(1, args.n_dense + 1)]
    index_rows = []
    for idx, (user, kind, n) in enumerate(users):
        blocks = build_session(user, idx, n, args.core, args.repeats, cores, train, caps, global_use, args.seed)
        session = {"user_id": user, "kind": kind, "image_root": args.data.as_posix(), "seed": args.seed,
                   "pool_sha1": sha, "response_fields": RESPONSE_FIELDS, "blocks": blocks}
        (args.out / f"{user}.json").write_text(json.dumps(session, indent=1), encoding="utf-8")
        row = {"user_id": user, "kind": kind, "first_task": blocks[0]["task"]}
        for b in blocks:
            base = [t for t in b["trials"] if t["repeat_of"] is None]
            per_scene = Counter(t["photo_id"] for t in base)
            row[f"{b['task']}_pairs"] = len(base)
            row[f"{b['task']}_repeats"] = len(b["trials"]) - len(base)
            row[f"{b['task']}_photos"] = len(per_scene)
            row[f"{b['task']}_max_per_photo"] = max(per_scene.values())
        index_rows.append(row)

    with open(args.out / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(index_rows[0]))
        w.writeheader()
        w.writerows(index_rows)
    coverage = {t: f"{len(global_use[t]) + len(cores[t])}/{len(train[t])}" for t in TASKS}
    manifest = {"settings": {k: (v.as_posix() if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "force"},
                "pool_sha1": sha, "per_photo_cap": {t: {str(n): c for n, c in caps[t].items()} for t in TASKS},
                "core_pair_ids": {t: [p["pair_id"] for p in cores[t]] for t in TASKS},
                "train_pairs_used": coverage, "users": index_rows}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    for r in index_rows:
        print(f"{r['user_id']:<5} {r['kind']:<8} first={r['first_task']:<11} "
              f"color {r['color_pairs']}+{r['color_repeats']} ({r['color_photos']} photos, max {r['color_max_per_photo']}/photo)  "
              f"composition {r['composition_pairs']}+{r['composition_repeats']} "
              f"({r['composition_photos']} photos, max {r['composition_max_per_photo']}/photo)")
    print(f"\ntrain pairs used by at least one session: color {coverage['color']}, composition {coverage['composition']}")
    print(f"Wrote {len(users)} sessions to {args.out}/")


if __name__ == "__main__":
    main()
