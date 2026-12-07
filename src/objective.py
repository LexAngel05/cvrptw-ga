"""f = D + penalty * max(0, routes - K)  (minimize); fitness = 1 / (1 + f)."""
from .decoder import decode


def total_distance(inst, routes):
    D = inst.D
    total = 0.0
    for r in routes:
        prev = 0
        for c in r:
            total += D[prev][c]
            prev = c
        total += D[prev][0]
    return total


def objective(inst, routes):
    return total_distance(inst, routes) + inst.penalty * max(0, len(routes) - inst.K)


def evaluate(inst, perm):
    """Returns (f, routes)."""
    routes = decode(inst, perm)
    return objective(inst, routes), routes


def fitness(f):
    return 1.0 / (1.0 + f)
