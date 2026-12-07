"""Generational GA with elitism over giant-tour permutations.

Every random decision goes through a `choices` object so a fixed tape can be
injected for the worksheet test (ScriptedChoices) instead of RandomChoices.
"""
import random
import time
from collections import deque
from dataclasses import dataclass, field

from .objective import evaluate, total_distance
from .operators import inversion, ox, swap, tournament


class RandomChoices:
    def __init__(self, rng, k=3, p_cross=0.9, p_inv=0.2, p_swap=0.2):
        self.rng, self.k = rng, k
        self.p_cross, self.p_inv, self.p_swap = p_cross, p_inv, p_swap

    def _pair(self, n):
        return tuple(sorted(self.rng.sample(range(n), 2)))

    def tournament(self, pop_size):
        return self.rng.sample(range(pop_size), self.k)

    def crossover(self, n):
        return self._pair(n) if self.rng.random() < self.p_cross else None

    def inversion(self, n):
        return self._pair(n) if self.rng.random() < self.p_inv else None

    def swap(self, n):
        return self._pair(n) if self.rng.random() < self.p_swap else None


class ScriptedChoices:
    """Replays a tape of (method, answer) in the exact order the GA asks."""

    def __init__(self, tape):
        self.tape = deque(tape)

    def _next(self, method):
        name, value = self.tape.popleft()
        assert name == method, f"tape expected {name}, GA asked {method}"
        return value

    def tournament(self, pop_size):
        return self._next("tournament")

    def crossover(self, n):
        return self._next("crossover")

    def inversion(self, n):
        return self._next("inversion")

    def swap(self, n):
        return self._next("swap")


@dataclass
class Result:
    best_f: float
    best_perm: list
    routes: list
    distance: float
    vehicles: int
    evals: int
    seconds: float
    history: list = field(default_factory=list)       # (evals, best-so-far f) after each generation
    populations: list = field(default_factory=list)   # only if keep_populations


def run_ga(inst, pop_size=100, generations=1000, elites=2, seed=None, choices=None,
           initial=None, keep_populations=False, on_generation=None, **params):
    """params (k, p_cross, p_inv, p_swap) go to RandomChoices when no choices given."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    choices = choices or RandomChoices(rng, **params)
    n = inst.n

    if initial is None:
        initial = [rng.sample(inst.customers, n) for _ in range(pop_size)]
    pop = [list(p) for p in initial]
    fs = [evaluate(inst, p)[0] for p in pop]
    evals = len(pop)

    best_i = min(range(pop_size), key=lambda k: (fs[k], k))
    best_f, best_perm = fs[best_i], pop[best_i][:]
    history = [(evals, best_f)]
    pops = [[p[:] for p in pop]] if keep_populations else []

    for _ in range(generations):
        order = sorted(range(pop_size), key=lambda k: (fs[k], k))
        new = [pop[k] for k in order[:elites]]
        new_fs = [fs[k] for k in order[:elites]]
        while len(new) < pop_size:
            a = pop[tournament(fs, choices.tournament(pop_size))]
            b = pop[tournament(fs, choices.tournament(pop_size))]
            cut = choices.crossover(n)
            if cut:
                c1, c2 = ox(a, b, *cut), ox(b, a, *cut)
            else:
                c1, c2 = a[:], b[:]
            for c in (c1, c2):
                inv = choices.inversion(n)
                if inv:
                    inversion(c, *inv)
                sw = choices.swap(n)
                if sw:
                    swap(c, *sw)
            for c in (c1, c2):
                if len(new) < pop_size:
                    f = evaluate(inst, c)[0]
                    evals += 1
                    new.append(c)
                    new_fs.append(f)
                    if f < best_f:
                        best_f, best_perm = f, c[:]
        pop, fs = new, new_fs
        history.append((evals, best_f))
        if on_generation:
            on_generation(len(history) - 1, evals, best_f, best_perm)
        if keep_populations:
            pops.append([p[:] for p in pop])

    _, routes = evaluate(inst, best_perm)
    return Result(best_f, best_perm, routes, total_distance(inst, routes), len(routes),
                  evals, time.perf_counter() - t0, history, pops)
