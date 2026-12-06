"""Piloto: ¿un LLM que lee el perfil de gusto reordena mejor que la popularidad? (arranque en frío)

Para cada usuario (con solo las 10 interacciones de data/taste_profiles_inputs/cold10/picks.json) se toman las
--n-cand películas más populares que no vio (likes de train de los demás; se excluye lo visto en train y valid).
Dos grupos, mismas candidatas:
  profile : Haiku ordena según el perfil de gusto hecho con sus 10 reseñas (data/taste_profiles/cold10)
  control : Haiku ordena "para un cinéfilo típico de Letterboxd" (aísla lo que el LLM sabe de las películas)
Se compara NDCG@10 (likes de test dentro de las candidatas) contra el orden por popularidad.

  python tools/llm_rerank.py --dump --n-users 20      # entradas para subagentes
  python tools/llm_rerank.py --eval                    # valida y compara
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")

ASK = {
    "profile": "Below is the taste profile of one film viewer, inferred from a few of their reviews, followed by "
               "{n} candidate films. Rank ALL candidates from the one this viewer would most likely enjoy to the least.",
    "control": "Below are {n} candidate films. Rank ALL of them from the one a typical active Letterboxd user would "
               "most likely enjoy to the least.",
}


def load(split_file, picks_file):
    split = json.load(open(split_file, encoding="utf-8"))
    picks = json.load(open(picks_file))
    liked, seen, cnt = {p: defaultdict(set) for p in split}, defaultdict(set), defaultdict(int)
    for p in split:
        for i in split[p]:
            if i["rating"] >= 4.0:
                liked[p][i["user"]].add(i["movie"])
            if p == "train":
                seen[i["user"]].add(i["movie"])
    for u, s in liked["train"].items():
        for m in s:
            cnt[m] += 1
    return split, picks, liked, seen, cnt


def candidates(u, liked, seen, cnt, n):
    excl = seen[u] | liked["valid"][u]
    c = {m: k - (m in liked["train"][u]) for m, k in cnt.items() if m not in excl}
    return [m for m, _ in sorted(c.items(), key=lambda x: (-x[1], x[0]))][:n]


def dump(args):
    from narec.config import Config
    from narec.data import load_movies
    meta = load_movies(Config())
    split, picks, liked, seen, cnt = load(args.split_file, args.picks)
    users = random.Random(args.seed).sample(sorted(picks), args.n_users)
    os.makedirs(args.inputs, exist_ok=True)
    plan = {}
    for u in users:
        cand = candidates(u, liked, seen, cnt, args.n_cand)
        plan[u] = cand
        lines = []
        for m in cand:
            md = meta.get(m, {})
            g = md.get("genres") or ""
            g = ", ".join(g) if isinstance(g, list) else str(g).strip("[]").replace("'", "")
            ov = " ".join((md.get("overview") or "").split()[:35])
            lines.append(f"- id: {m} | {md.get('title', m)} ({md.get('year', '?')}) | {g} | {ov}")
        prof = json.load(open(os.path.join(args.profiles, f"{u}.json"), encoding="utf-8"))
        for arm in ("profile", "control"):
            head = f"User id: {u}\nArm: {arm}\n\n" + ASK[arm].format(n=len(cand)) + "\n\n"
            if arm == "profile":
                head += (f"Taste profile: {prof['summary']}\nValues: {'; '.join(prof['values'])}\n"
                         f"Dislikes: {'; '.join(prof['dislikes'])}\n\n")
            tail = ('\n\nAnswer with only a JSON object: {"user": "<user id above>", "arm": "<arm above>", '
                    '"ranking": [the ids of ALL ' + str(len(cand)) + ' candidates, best first, each exactly once]}\n')
            os.makedirs(os.path.join(args.inputs, arm), exist_ok=True)
            with open(os.path.join(args.inputs, arm, f"{u}.txt"), "w", encoding="utf-8") as f:
                f.write(head + "Candidates:\n" + "\n".join(lines) + tail)
    json.dump(plan, open(os.path.join(args.inputs, "plan.json"), "w"), indent=1)
    print(f"{len(users)} usuarios · {args.n_cand} candidatas · entradas en {args.inputs}/{{profile,control}}")
    print(" ".join(users))


def ndcg(order, rel, k=10):
    if not rel:
        return np.nan
    dcg = sum(1 / np.log2(j + 2) for j, m in enumerate(order[:k]) if m in rel)
    return dcg / sum(1 / np.log2(j + 2) for j in range(min(k, len(rel))))


def evaluate(args):
    split, picks, liked, seen, cnt = load(args.split_file, args.picks)
    plan = json.load(open(os.path.join(args.inputs, "plan.json")))
    res = defaultdict(dict)
    for u, cand in plan.items():
        res["popularidad"][u] = ndcg(cand, liked["test"][u])
        for arm in ("profile", "control"):
            f = os.path.join(args.out, arm, f"{u}.json")
            if not os.path.exists(f):
                print(f"  falta {arm}/{u}"); continue
            r = json.load(open(f, encoding="utf-8"))
            if r.get("user") != u or r.get("arm") != arm:
                print(f"  {arm}/{u}: user/arm no coinciden ({r.get('user')}, {r.get('arm')})"); continue
            rk = [m for m in dict.fromkeys(r["ranking"]) if m in cand]
            missing = [m for m in cand if m not in rk]
            if len(rk) < len(cand):
                print(f"  {arm}/{u}: {len(missing)} candidatas omitidas (van al final, en orden de popularidad)")
            res[arm][u] = ndcg(rk + missing, liked["test"][u])
    rng = np.random.default_rng(0)
    users = [u for u in plan if all(u in res[a] for a in res)]
    print(f"\n{len(users)} usuarios con las 3 listas · NDCG@10 dentro de {len(next(iter(plan.values())))} candidatas")
    for a in ("popularidad", "control", "profile"):
        print(f"  {a:12s} {np.nanmean([res[a][u] for u in users]):.4f}")
    for a, b in (("control", "popularidad"), ("profile", "popularidad"), ("profile", "control")):
        d = np.array([res[a][u] - res[b][u] for u in users]); d = d[~np.isnan(d)]
        bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        print(f"  {a} − {b}: {d.mean():+.4f} IC95 [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] "
              f"· gana {int((d > 0).sum())} / pierde {int((d < 0).sum())} / empata {int((d == 0).sum())}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-file", default="runs/pca_fulltext/data/split.json")
    ap.add_argument("--picks", default="data/taste_profiles_inputs/cold10/picks.json")
    ap.add_argument("--profiles", default="data/taste_profiles/cold10")
    ap.add_argument("--inputs", default="data/llm_rerank_inputs")
    ap.add_argument("--out", default="data/llm_rerank")
    ap.add_argument("--n-users", type=int, default=20)
    ap.add_argument("--n-cand", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()
    dump(args) if args.dump else evaluate(args)


if __name__ == "__main__":
    main()
