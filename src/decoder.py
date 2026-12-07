"""Greedy split: giant-tour permutation -> feasible routes (depot implicit)."""
import logging

log = logging.getLogger(__name__)


def decode(inst, perm):
    D, demand, ready, due, service, Q = inst.D, inst.demand, inst.ready, inst.due, inst.service, inst.Q
    routes = [[]]
    load, time, prev = 0, 0.0, 0
    for c in perm:
        arrive = time + D[prev][c]
        start = max(arrive, ready[c])
        back = start + service[c] + D[c][0]
        if routes[-1] and (load + demand[c] > Q or arrive > due[c] or back > due[0]):
            # close current route, open a new one from the depot
            routes.append([])
            load, prev = 0, 0
            arrive = D[0][c]
            start = max(arrive, ready[c])
            if demand[c] > Q or arrive > due[c] or start + service[c] + D[c][0] > due[0]:
                log.error("customer %s infeasible even from a fresh truck", c)
        routes[-1].append(c)
        load += demand[c]
        time = start + service[c]
        prev = c
    return routes if routes[0] else []
