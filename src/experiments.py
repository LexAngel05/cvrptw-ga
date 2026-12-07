"""Experiment runner (plan experimental de la propuesta).

    python -m src.experiments run                 # GA + random + I1, 30 seeds, all 6 instances
    python -m src.experiments run --runs 3 --generations 50     # quick check
    python -m src.experiments sweep --instances C101_25 R101_25  # p_mut x tournament k
    python -m src.experiments summary             # table + Mann-Whitney + convergence plot

The budget is evaluations: random search gets exactly the GA's count,
pop + generations * (pop - elites)  (98,100 for 100 x 1000 with 2 elites).
"""
import argparse
import csv
import os
import random
from multiprocessing import Pool
from pathlib import Path

from .baselines import i1_best, random_search
from .ga import run_ga
from .instance import read_solomon

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
CHECKPOINT = 1000  # convergence curve resolution, in evaluations

RUN_FIELDS = ["instance", "method", "seed", "K", "f", "distance", "vehicles", "evals",
              "seconds", "gap_pct", "p_mut", "k", "routes"]


def load_bks():
    with open(DATA / "bks.csv", newline="") as f:
        return {r["instance"]: r for r in csv.DictReader(f)}


_cache = {}


def get_instance(name):
    if name not in _cache:
        b = load_bks()[name]
        n = int(b["n_customers"]) if b["n_customers"] else None
        _cache[name] = read_solomon(DATA / b["file"], n_customers=n, K=int(b["vehicles"]))
    return _cache[name]


def checkpoints(history, budget):
    """Best-so-far f at every CHECKPOINT evaluations (step function of history)."""
    out, h = [], 0
    for e in range(CHECKPOINT, budget + 1, CHECKPOINT):
        while h + 1 < len(history) and history[h + 1][0] <= e:
            h += 1
        out.append((e, history[h][1]))
    return out


def one_run(job):
    name, method, seed, gens, pop, p_mut, k = job
    inst = get_instance(name)
    budget = pop + gens * (pop - 2)
    if method == "GA":
        res = run_ga(inst, pop_size=pop, generations=gens, seed=seed, k=k, p_inv=p_mut, p_swap=p_mut)
    elif method == "GA+I1":
        # individual 0 = I1 routes concatenated (decodes back to the same routes),
        # the other pop-1 are random; seconds include building I1
        seed_sol = i1_best(inst)
        rng = random.Random(seed)
        initial = [seed_sol.best_perm] + [rng.sample(inst.customers, inst.n) for _ in range(pop - 1)]
        res = run_ga(inst, pop_size=pop, generations=gens, seed=seed, initial=initial,
                     k=k, p_inv=p_mut, p_swap=p_mut)
        res.seconds += seed_sol.seconds
    elif method == "Random":
        res = random_search(inst, budget, seed=seed)
    else:
        res = i1_best(inst)
    bks = float(load_bks()[name]["distance"])
    row = dict(instance=name, method=method, seed=seed, K=inst.K, f=res.best_f,
               distance=res.distance, vehicles=res.vehicles, evals=res.evals,
               seconds=round(res.seconds, 3), gap_pct=100 * (res.distance - bks) / bks,
               p_mut=p_mut if method.startswith("GA") else "", k=k if method.startswith("GA") else "",
               routes=" | ".join("-".join(map(str, [0, *r, 0])) for r in res.routes))
    curve = [(name, method, seed, e, f) for e, f in checkpoints(res.history, budget)] if res.history else []
    return row, curve


def execute(jobs, runs_path, curve_path, workers):
    RESULTS.mkdir(exist_ok=True)
    with open(runs_path, "w", newline="") as fr, open(curve_path, "w", newline="") as fc:
        wr = csv.DictWriter(fr, RUN_FIELDS)
        wr.writeheader()
        wc = csv.writer(fc)
        wc.writerow(["instance", "method", "seed", "evals", "best_f"])
        with Pool(workers) as pool:
            for i, (row, curve) in enumerate(pool.imap_unordered(one_run, jobs), 1):
                wr.writerow(row)
                wc.writerows(curve)
                fr.flush()
                print(f"[{i}/{len(jobs)}] {row['instance']} {row['method']} seed={row['seed']} "
                      f"f={row['f']:.2f} veh={row['vehicles']} gap={row['gap_pct']:.1f}% "
                      f"{row['seconds']}s", flush=True)


def summary(runs_path, curve_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from scipy.stats import mannwhitneyu, wilcoxon

    df = pd.read_csv(runs_path)
    table = df.groupby(["instance", "method"]).agg(
        median_f=("f", "median"), mean_f=("f", "mean"), std_f=("f", "std"), best_f=("f", "min"),
        median_distance=("distance", "median"), median_vehicles=("vehicles", "median"),
        median_gap_pct=("gap_pct", "median"), median_seconds=("seconds", "median"), runs=("f", "size"))
    print(table.round(2).to_string())
    table.round(4).to_csv(RESULTS / "summary.csv")

    tests = []
    # Random / GA have 30 runs -> Mann-Whitney U (rank-sum).
    # I1 is deterministic (1 value): rank-sum with 30 vs 1 can never reach p < 0.05,
    # so use the one-sample Wilcoxon signed-rank test of the GA runs against that value.
    for inst, g in df.groupby("instance"):
        for method in ("GA", "GA+I1"):
            a = g[g.method == method].f
            for other in ("Random", "I1", "GA"):
                o = g[g.method == other].f
                if other == method or not len(a) or not len(o):
                    continue
                if other == "I1":
                    diff = a - o.iloc[0]
                    p = 1.0 if (diff == 0).all() else wilcoxon(diff, alternative="two-sided").pvalue
                    test = "Wilcoxon signed-rank vs constant"
                else:
                    p = mannwhitneyu(a, o, alternative="two-sided").pvalue
                    test = "Mann-Whitney U"
                tests.append(dict(instance=inst, method=method, vs=other, test=test,
                                  median=a.median(), other_median=o.median(), p_value=p,
                                  better_significant=bool(p < 0.05 and a.median() < o.median())))
    tests = pd.DataFrame(tests)
    print("\nGA vs baselines (alpha = 0.05):")
    print(tests.to_string(index=False))
    tests.to_csv(RESULTS / "wilcoxon.csv", index=False)

    if os.path.exists(curve_path):
        cv = pd.read_csv(curve_path)
        for inst, g in cv.groupby("instance"):
            fig, ax = plt.subplots(figsize=(7, 4))
            for method, m in g.groupby("method"):
                med = m.groupby("evals").best_f.median()
                ax.plot(med.index, med.values, label=method)
            if (df.method == "I1").any():
                i1f = df[(df.instance == inst) & (df.method == "I1")].f
                if len(i1f):
                    ax.axhline(i1f.iloc[0], ls="--", c="gray", label="I1")
            ax.set(title=inst, xlabel="evaluations", ylabel="best f (median over runs)", yscale="log")
            ax.legend()
            fig.tight_layout()
            fig.savefig(RESULTS / f"convergence_{inst}.png", dpi=120)
            plt.close(fig)

        # convergence table: median best f at a few budget points
        med = cv.groupby(["instance", "method", "evals"]).best_f.median().unstack("evals")
        cols = [c for c in (1000, 10000, 25000, 50000, 75000, 98000) if c in med.columns]
        table = med[cols]
        # I1 builds one solution and stops: same value in every column (for comparison)
        for _, r in df[df.method == "I1"].iterrows():
            table.loc[(r.instance, "I1"), :] = r.f
        table = table.sort_index().round(1)
        print("\nConvergence table (median best f at N evaluations):")
        print(table.to_string())
        table.to_csv(RESULTS / "convergence_table.csv")

        # all instances in one figure, Spanish labels, for the slides
        insts = sorted(cv.instance.unique(), key=lambda s: (not s.endswith("_25"), s))
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        colors = {"Random": "tab:green", "GA": "tab:blue", "GA+I1": "tab:orange"}
        labels = {"Random": "Aleatoria", "GA": "GA", "GA+I1": "GA+I1"}
        for ax, inst in zip(axes.flat, insts):
            for method, m in cv[cv.instance == inst].groupby("method"):
                s = m.groupby("evals").best_f.median()
                ax.plot(s.index, s.values, label=labels[method], c=colors[method], lw=2)
            i1f = df[(df.instance == inst) & (df.method == "I1")].f
            if len(i1f):
                ax.axhline(i1f.iloc[0], ls="--", c="gray", label="I1")
            ax.set(title=inst, yscale="log", xlabel="evaluaciones", ylabel="mejor f (mediana de 30)")
        axes.flat[0].legend()
        fig.suptitle("Convergencia: mejor f encontrado vs evaluaciones (menor es mejor)")
        fig.tight_layout()
        fig.savefig(RESULTS / "convergencia_todas.png", dpi=130)
        plt.close(fig)
        print(f"\nPlots in {RESULTS}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "sweep", "summary"])
    ap.add_argument("--instances", nargs="+", default=None)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--generations", type=int, default=1000)
    ap.add_argument("--pop", type=int, default=100)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--tag", default="", help="suffix for output files")
    a = ap.parse_args()

    names = a.instances or list(load_bks())
    seeds = range(1, a.runs + 1)
    runs_path = RESULTS / f"{a.mode if a.mode != 'summary' else 'run'}{a.tag}_runs.csv"
    curve_path = RESULTS / f"{a.mode if a.mode != 'summary' else 'run'}{a.tag}_curves.csv"

    if a.mode == "run":
        jobs = [(n, "I1", 0, a.generations, a.pop, 0.2, 3) for n in names]
        jobs += [(n, m, s, a.generations, a.pop, 0.2, 3)
                 for n in names for m in ("GA", "GA+I1", "Random") for s in seeds]
        execute(jobs, runs_path, curve_path, a.workers)
    elif a.mode == "sweep":
        jobs = [(n, "GA", s, a.generations, a.pop, pm, k)
                for n in names for pm in (0.1, 0.2, 0.3) for k in (2, 3, 5) for s in seeds]
        execute(jobs, runs_path, curve_path, a.workers)
    else:
        summary(runs_path, curve_path)


if __name__ == "__main__":
    main()
