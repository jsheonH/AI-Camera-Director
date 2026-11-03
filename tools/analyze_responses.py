# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Check and summarize A/B responses (responses_<user>.csv from collect.html or C's interface).

For each user:
  - completeness: every trial of the session answered, pair/side matching the session file;
  - timing: session length, median response time, very fast (<500 ms) and very slow (>15 s) answers;
  - left/right bias: share of "left" answers with an exact two-sided binomial p-value;
  - self-consistency: the repeated pairs (shown again with sides swapped) answered the same way.
Across users: agreement on the shared core pairs.
Per factor (all users pooled):
  - "kept original": share of 0-vs-x pairs where the unedited level won (color: level 0;
    composition: zoom 1.0 or shift 0);
  - "chose higher": share of pairs where the higher level won (more exposure, more contrast, ...,
    tighter crop for zoom, subject further right / lower for shift_x / shift_y).
With pilot-sized data these are sanity checks, not findings.

Usage
  uv run tools/analyze_responses.py responses_p01.csv --sessions sessions_pilot
  uv run tools/analyze_responses.py responses/*.csv --sessions sessions --out analysis/responses.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from math import comb
from pathlib import Path

FAST_MS, SLOW_MS = 500, 15000


def binom_p(k: int, n: int) -> float:
    """Exact two-sided binomial test against p = 0.5."""
    if n == 0:
        return 1.0
    pk = comb(n, k)
    return min(1.0, sum(comb(n, i) for i in range(n + 1) if comb(n, i) <= pk) / 2 ** n)


def load_pairs(data: Path) -> dict[str, dict]:
    pairs = {}
    for task in ("color", "composition"):
        with open(data / f"pairs_{task}.jsonl", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    pairs[r["pair_id"]] = r
    return pairs


def neutral_level(task: str, factor: str) -> float:
    return 1.0 if (task, factor) == ("composition", "zoom") else 0.0


def higher_is(task: str, factor: str) -> str:
    if task == "composition":
        return {"zoom": "tighter crop", "shift_x": "subject further right", "shift_y": "subject lower"}[factor]
    return f"more {factor}"


def chose_higher(task: str, factor: str, la: float, lb: float, choice: str) -> bool:
    won, lost = (la, lb) if choice == "a" else (lb, la)
    return won < lost if (task, factor) == ("composition", "zoom") else won > lost  # zoom < 1 is tighter


def pct(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.0f}%)" if n else "-"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("responses", nargs="+", type=Path, help="responses_<user>.csv files")
    ap.add_argument("--sessions", type=Path, default=Path("sessions"), help="folder with <user>.json (default sessions/)")
    ap.add_argument("--data", type=Path, default=Path("data"), help="pair pool folder (default data/)")
    ap.add_argument("--out", type=Path, help="also write one joined row per answer to this CSV (for B)")
    args = ap.parse_args()

    pairs = load_pairs(args.data)
    rows_by_user: dict[str, list[dict]] = defaultdict(list)
    for path in args.responses:
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows_by_user[r["user_id"]].append(r)

    joined, problems = [], []
    core_choice: dict[str, dict[str, str]] = defaultdict(dict)  # pair_id -> user -> a|b
    for user, rows in sorted(rows_by_user.items()):
        sess_path = args.sessions / f"{user}.json"
        if not sess_path.is_file():
            problems.append(f"{user}: no session file {sess_path}")
            continue
        session = json.loads(sess_path.read_text(encoding="utf-8"))
        trials = {t["trial"]: t for b in session["blocks"] for t in b["trials"]}
        rows.sort(key=lambda r: int(r["trial"]))
        seen = Counter(int(r["trial"]) for r in rows)
        if dup := [k for k, c in seen.items() if c > 1]:
            problems.append(f"{user}: trials answered twice {dup[:10]}")
        if missing := sorted(set(trials) - set(seen)):
            problems.append(f"{user}: {len(missing)} of {len(trials)} trials unanswered (first {missing[:10]})")

        by_trial = {}
        for r in rows:
            t = trials.get(int(r["trial"]))
            if not t or t["pair_id"] != r["pair_id"] or t["shown_left"] != r["shown_left"]:
                problems.append(f"{user} trial {r['trial']}: does not match the session file")
                continue
            if r["choice"] not in ("a", "b"):
                problems.append(f"{user} trial {r['trial']}: choice {r['choice']!r}")
                continue
            p = pairs[r["pair_id"]]
            j = {"user_id": user, "trial": t["trial"], "task": t["task"], "pair_id": r["pair_id"],
                 "photo_id": p["photo_id"], "category": p["category"], "factor": p["factor"],
                 "template_id": p["template_id"], "level_a": p["a"]["level"], "level_b": p["b"]["level"],
                 "shown_left": r["shown_left"], "choice": r["choice"],
                 "chose_left": r["choice"] == r["shown_left"], "rt_ms": int(r["rt_ms"]),
                 "timestamp": r["timestamp"], "core": t["core"], "repeat_of": t["repeat_of"]}
            joined.append(j)
            by_trial[t["trial"]] = j
            if t["core"] and t["repeat_of"] is None:
                core_choice[r["pair_id"]][user] = r["choice"]

        ans = list(by_trial.values())
        if not ans:
            continue
        rts = [j["rt_ms"] for j in ans]
        stamps = [datetime.fromisoformat(j["timestamp"].replace("Z", "+00:00")) for j in ans]
        minutes = ((max(stamps) - min(stamps)).total_seconds() + ans[0]["rt_ms"] / 1000) / 60
        left = sum(j["chose_left"] for j in ans)
        print(f"\n=== {user}  ({session['kind']}, {len(ans)}/{len(trials)} answered)")
        print(f"time        {minutes:.1f} min total; median answer {statistics.median(rts) / 1000:.1f} s; "
              f"<{FAST_MS} ms: {sum(x < FAST_MS for x in rts)}; >{SLOW_MS // 1000} s: {sum(x > SLOW_MS for x in rts)}")
        for b in session["blocks"]:
            bt = [j["rt_ms"] for j in ans if j["task"] == b["task"]]
            if bt:
                print(f"  {b['task']:<12}{len(bt)} answers, {sum(bt) / 60000:.1f} min of viewing, median {statistics.median(bt) / 1000:.1f} s")
        print(f"left/right  chose left {pct(left, len(ans))}, binomial p = {binom_p(left, len(ans)):.2f}")
        reps = [j for j in ans if j["repeat_of"] is not None]
        same = [j for j in reps if j["repeat_of"] in by_trial and by_trial[j["repeat_of"]]["choice"] == j["choice"]]
        print(f"repeats     same answer {pct(len(same), len(reps))}"
              + "".join(f"\n  trial {by_trial[j['repeat_of']]['trial']} -> {j['trial']} {j['template_id']}: "
                        f"{by_trial[j['repeat_of']]['choice']} then {j['choice']}"
                        + ("" if j in same else "   <- changed") for j in reps if j["repeat_of"] in by_trial))
        slow = sorted((j for j in ans if j["rt_ms"] > SLOW_MS), key=lambda j: -j["rt_ms"])
        for j in slow:
            print(f"  slow: trial {j['trial']} {j['pair_id']} {j['rt_ms'] / 1000:.1f} s")

    if len(core_choice) and len({u for d in core_choice.values() for u in d}) > 1:
        users = sorted({u for d in core_choice.values() for u in d})
        print(f"\n=== core pairs ({len(core_choice)} pairs, {len(users)} users)")
        agree = []
        for u, v in combinations(users, 2):
            shared = [pid for pid, d in core_choice.items() if u in d and v in d]
            k = sum(core_choice[pid][u] == core_choice[pid][v] for pid in shared)
            agree.append((k, len(shared)))
            print(f"  {u} vs {v}: agree on {pct(k, len(shared))}")
        k, n = sum(a for a, _ in agree), sum(b for _, b in agree)
        print(f"  overall pairwise agreement {pct(k, n)} (chance = 50%)")

    print("\n=== per factor (first answers only; repeats excluded)")
    stats = defaultdict(lambda: Counter())
    for j in joined:
        if j["repeat_of"] is not None:
            continue
        key = (j["task"], j["factor"])
        la, lb = float(j["level_a"]), float(j["level_b"])
        n0 = neutral_level(*key)
        stats[key]["n"] += 1
        stats[key]["higher"] += chose_higher(j["task"], j["factor"], la, lb, j["choice"])
        if n0 in (la, lb):
            stats[key]["vs_orig"] += 1
            stats[key]["kept_orig"] += (la if j["choice"] == "a" else lb) == n0
    print(f"  {'task':<12}{'factor':<13}{'n':>3}  {'kept original':<17}chose higher")
    for (task, factor), c in sorted(stats.items()):
        print(f"  {task:<12}{factor:<13}{c['n']:>3}  {pct(c['kept_orig'], c['vs_orig']):<17}"
              f"{pct(c['higher'], c['n'])}  ({higher_is(task, factor)})")

    if problems:
        print("\nPROBLEMS:", *problems, sep="\n  ")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(joined[0]))
            w.writeheader()
            w.writerows(joined)
        print(f"\nWrote {len(joined)} joined answers to {args.out}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
