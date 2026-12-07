"""Baselines: random search (same decoder, same budget) and Solomon I1 insertion."""
import logging
import random
import time

from .ga import Result
from .objective import evaluate, objective, total_distance

log = logging.getLogger(__name__)


def random_search(inst, n_evals, seed=None):
    t0 = time.perf_counter()
    rng = random.Random(seed)
    best_f, best_perm, history = float("inf"), None, []
    for e in range(1, n_evals + 1):
        perm = rng.sample(inst.customers, inst.n)
        f, _ = evaluate(inst, perm)
        if f < best_f:
            best_f, best_perm = f, perm
        history.append((e, best_f))
    _, routes = evaluate(inst, best_perm)
    return Result(best_f, best_perm, routes, total_distance(inst, routes), len(routes),
                  n_evals, time.perf_counter() - t0, history)


# ---------------------------------------------------------------- Solomon I1

def schedule(inst, route):
    """Service start time at each customer + arrival back at the depot,
    or None if capacity, a time window, or the depot due date is violated."""
    D, t, prev, load, starts = inst.D, 0.0, 0, 0, []
    for c in route:
        arrive = t + D[prev][c]
        if arrive > inst.due[c]:
            return None
        s = max(arrive, inst.ready[c])
        starts.append(s)
        t, prev, load = s + inst.service[c], c, load + inst.demand[c]
    back = t + D[prev][0]
    if back > inst.due[0] or load > inst.Q:
        return None
    starts.append(back)
    return starts


def i1(inst, mu=1.0, lam=1.0, a1=1.0, a2=0.0, seed_rule="far"):
    """Solomon (1987) I1. Ties: lower customer number, then leftmost position.

    The worksheet's simplified I1 (lowest c1 wins, seed = earliest due date)
    is i1(inst, mu=1, lam=0, a1=1, a2=0, seed_rule="due"), since c2 = -c1 when lam = 0.
    """
    D = inst.D
    if seed_rule == "far":
        seed_key = lambda u: (-D[0][u], u)
    elif seed_rule == "due":
        seed_key = lambda u: (inst.due[u], u)
    else:
        raise ValueError(seed_rule)

    unrouted, routes = set(inst.customers), []
    while unrouted:
        seed = min(unrouted, key=seed_key)
        unrouted.remove(seed)
        route = [seed]
        if schedule(inst, route) is None:
            log.error("seed customer %s infeasible on its own route", seed)
        while True:
            old = schedule(inst, route)
            if old is None:
                break
            load = sum(inst.demand[c] for c in route)
            # departure time from the node before each insertion position
            depart = [0.0] + [s + inst.service[c] for s, c in zip(old, route)]
            best = None  # (c2, u, position)
            for u in sorted(unrouted):
                if load + inst.demand[u] > inst.Q:
                    continue
                best_u = None  # (c1, position)
                for p in range(len(route) + 1):
                    i = route[p - 1] if p > 0 else 0
                    j = route[p] if p < len(route) else 0
                    if depart[p] + D[i][u] > inst.due[u]:
                        continue  # would arrive at u after its due date
                    new = schedule(inst, route[:p] + [u] + route[p:])
                    if new is None:
                        continue
                    c11 = D[i][u] + D[u][j] - mu * D[i][j]
                    c12 = new[p + 1] - old[p]          # push-forward at j
                    c1 = a1 * c11 + a2 * c12
                    if best_u is None or c1 < best_u[0]:
                        best_u = (c1, p)
                if best_u is not None:
                    c2 = lam * D[0][u] - best_u[0]
                    if best is None or c2 > best[0]:
                        best = (c2, u, best_u[1])
            if best is None:
                break
            _, u, p = best
            route.insert(p, u)
            unrouted.remove(u)
        routes.append(route)
    return routes


SOLOMON_PARAMS = [(1, 1, 1, 0), (1, 2, 1, 0), (1, 1, 0, 1), (1, 2, 0, 1)]  # (mu, lam, a1, a2)


def i1_best(inst):
    """Run the 4 standard parameter sets x 2 seed rules, keep the lowest f."""
    t0 = time.perf_counter()
    best = None
    for mu, lam, a1, a2 in SOLOMON_PARAMS:
        for rule in ("far", "due"):
            routes = i1(inst, mu, lam, a1, a2, rule)
            f = objective(inst, routes)
            if best is None or f < best[0]:
                best = (f, routes)
    f, routes = best
    perm = [c for r in routes for c in r]
    return Result(f, perm, routes, total_distance(inst, routes), len(routes),
                  0, time.perf_counter() - t0)
