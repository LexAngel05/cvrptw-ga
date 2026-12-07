"""CVRPTW instance: data arrays indexed by node (0 = depot) + distance matrix."""
import math
from dataclasses import dataclass


@dataclass
class Instance:
    name: str
    demand: list
    ready: list
    due: list
    service: list
    Q: float            # truck capacity
    K: int              # trucks allowed before the penalty kicks in
    D: list             # D[i][j], full precision
    penalty: float = 1000.0
    x: list = None
    y: list = None

    @property
    def n(self):
        return len(self.demand) - 1

    @property
    def customers(self):
        return list(range(1, self.n + 1))


def distance_matrix(x, y):
    m = len(x)
    return [[math.hypot(x[i] - x[j], y[i] - y[j]) for j in range(m)] for i in range(m)]


def read_solomon(path, n_customers=None, K=None, penalty=1000.0):
    """Parse a Solomon / Gehring-Homberger file.

    n_customers: keep depot + customers 1..n (e.g. 25 for the small instances).
    K: vehicle limit for the penalty; None uses the file's NUMBER (usually generous).
    """
    with open(path, encoding="latin-1") as f:
        lines = [ln.split() for ln in f if ln.strip()]
    name = lines[0][0]

    def numeric(tokens):
        try:
            return [float(t) for t in tokens]
        except ValueError:
            return None

    rows = [r for r in (numeric(ln) for ln in lines[1:]) if r]
    vehicles, capacity = next(r for r in rows if len(r) == 2)
    nodes = [r for r in rows if len(r) == 7]
    if n_customers is not None:
        nodes = nodes[: n_customers + 1]

    x = [r[1] for r in nodes]
    y = [r[2] for r in nodes]
    return Instance(
        name=name if n_customers is None else f"{name}_{n_customers}",
        demand=[r[3] for r in nodes],
        ready=[r[4] for r in nodes],
        due=[r[5] for r in nodes],
        service=[r[6] for r in nodes],
        Q=capacity,
        K=int(vehicles) if K is None else K,
        D=distance_matrix(x, y),
        penalty=penalty,
        x=x,
        y=y,
    )
