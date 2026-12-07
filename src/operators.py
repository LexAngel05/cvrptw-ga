"""GA operators. Positions are 0-based inclusive (i <= j)."""


def tournament(fs, contestants):
    """Index of the contestant with the lowest f; ties -> lower index."""
    return min(contestants, key=lambda k: (fs[k], k))


def ox(p1, p2, i, j, fill="left"):
    """Order crossover: child keeps p1[i..j] in place, the rest come in p2's order.

    fill="left": fill empty slots left to right, p2 read from the start (worksheet).
    fill="wrap": classic Davis OX, fill and read p2 starting after j, wrapping around.
    """
    n = len(p1)
    child = [None] * n
    child[i : j + 1] = p1[i : j + 1]
    kept = set(child[i : j + 1])
    if fill == "left":
        order = p2
        slots = [k for k in range(n) if child[k] is None]
    elif fill == "wrap":
        order = p2[j + 1 :] + p2[: j + 1]
        slots = [k % n for k in range(j + 1, j + 1 + n) if child[k % n] is None]
    else:
        raise ValueError(fill)
    rest = [c for c in order if c not in kept]
    for k, c in zip(slots, rest):
        child[k] = c
    return child


def inversion(perm, i, j):
    """Reverse perm[i..j] in place (a 2-opt move)."""
    perm[i : j + 1] = perm[i : j + 1][::-1]
    return perm


def swap(perm, i, j):
    perm[i], perm[j] = perm[j], perm[i]
    return perm
