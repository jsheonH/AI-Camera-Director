"""Question-selection strategies on simulated users, new-scene protocol.

Mirrors ai_camera_director/services/preference_service.py (branch Joseph-mobile-webcam):
  random     : next question drawn at random from the pending training pairs
  diversity  : restrict to the least-exposed source photos, then random
  adaptive   : restrict to the least-exposed source photos, then the pair whose
               predicted probability is closest to 0.5 (needs >= 6 choices)
Models, features, pools and simulated users come unchanged from the Part B notebook.
"""
import sys, json
import numpy as np
from scipy.special import expit
import nbcore as m   # built by build_nbcore.py from the Part B notebook

CHECK = [6, 10, 20, 40, 80]
N_TEST = 400


def make_pool(pool, scenes, k, rng):
    """fixed set of k candidate pairs per training scene: (scene, i, j)"""
    out = []
    for s in scenes:
        n = len(pool[s])
        seen = set()
        while len(seen) < k:
            i, j = rng.choice(n, 2, replace=False)
            seen.add((int(i), int(j)))
        out += [(s, i, j) for i, j in sorted(seen)]
    return out


def run_once(user, pool, rep, k_per_scene, strategy, retrain_every=1):
    kind = user["kind"]
    scenes = list(pool)
    held = scenes[rep % len(scenes)]
    train_s = [s for s in scenes if s != held]
    rng = np.random.default_rng(50_000 + rep)            # shared by all strategies in this rep
    pairs = make_pool(pool, train_s, k_per_scene, rng)
    u = rng.random(len(pairs))                           # one answer per pair, same for every strategy
    FA = np.array([pool[s][i] for s, i, j in pairs])
    FB = np.array([pool[s][j] for s, i, j in pairs])
    pA = expit(FA @ user["w"] - FB @ user["w"])
    ans = (u < pA).astype(int)
    scene_of = np.array([train_s.index(s) for s, _, _ in pairs])
    TA, TB, ty = m.sample_pairs(pool, user, N_TEST, rng, [held])

    pick_rng = np.random.default_rng(90_000 + 7 * rep + {"random": 0, "diversity": 1, "adaptive": 2}[strategy])
    asked, exposure = [], np.zeros(len(train_s), int)
    pending = np.ones(len(pairs), bool)
    model, acc = None, {}
    for n in range(1, max(CHECK) + 1):
        idx = np.flatnonzero(pending)
        if strategy != "random":
            least = exposure[scene_of[idx]].min()
            idx = idx[exposure[scene_of[idx]] == least]
        if strategy == "adaptive" and model is not None and model.is_personalized:
            p = expit(model.score(FA[idx]) - model.score(FB[idx]))
            unc = np.abs(p - 0.5)
            best = idx[np.flatnonzero(np.isclose(unc, unc.min()))]
            choice = int(pick_rng.choice(best))
        else:
            choice = int(pick_rng.choice(idx))
        asked.append(choice); pending[choice] = False; exposure[scene_of[choice]] += 1
        if strategy == "adaptive" and n >= 6 and (n % retrain_every == 0 or n == 6):
            model = m.PreferenceRanker(kind, prior="generic").fit(FA[asked], FB[asked], ans[asked])
        if n in CHECK:
            final = m.PreferenceRanker(kind, prior="generic").fit(FA[asked], FB[asked], ans[asked])
            acc[n] = m.pairwise_accuracy(final, TA, TB, ty)
    gen = m.pairwise_accuracy(m.GenericRanker(kind), TA, TB, ty)
    ora = m.pairwise_accuracy(m.OracleRanker(user), TA, TB, ty)
    return acc, gen, ora


def main(reps, k_per_scene):
    variants = [("random", 1), ("diversity", 1), ("adaptive", 1), ("adaptive", 10)]
    out = {}
    for name, user in m.USERS.items():
        pool = m.comp_pool if user["kind"] == "composition" else m.color_pool
        res = {f"{s}@{r}": [] for s, r in variants}
        gens, oras = [], []
        for rep in range(reps):
            for s, r in variants:
                acc, gen, ora = run_once(user, pool, rep, k_per_scene, s, r)
                res[f"{s}@{r}"].append([acc[n] for n in CHECK])
            gens.append(gen); oras.append(ora)
        out[name] = {k: np.array(v).tolist() for k, v in res.items()}
        out[name]["generic"] = gens; out[name]["oracle"] = oras
        print(f"\n{name}   generic {np.mean(gens):.3f}   oracle {np.mean(oras):.3f}   reps {reps}, {k_per_scene} pairs/scene")
        print("  choices               " + "".join(f"{n:>8}" for n in CHECK))
        for k, v in res.items():
            print(f"  {k:<20} " + "".join(f"{a:>8.3f}" for a in np.mean(v, axis=0)))
        for k in ("diversity@1", "adaptive@1", "adaptive@10"):
            d = np.array(res[k]) - np.array(res["random@1"])
            se = d.std(axis=0, ddof=1) / np.sqrt(len(d))
            print(f"  {k+' - random':<20} " + "".join(f"{a:>+8.3f}" for a in d.mean(axis=0)))
            print(f"  {'   standard error':<20} " + "".join(f"{a:>8.3f}" for a in se))
    json.dump(out, open(f"results_k{k_per_scene}_r{reps}.json", "w"))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
