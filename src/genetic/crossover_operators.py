import numpy as np
from .genetic_algorithm import prevent_empty_chromosome


def check(p1, p2):
    if len(p1) != len(p2):
        raise ValueError("Parents must have the same length")


def single_point_crossover(p1, p2, rng):
    check(p1, p2)
    point = rng.integers(1, len(p1))
    c1 = np.concatenate((p1[:point], p2[point:]))
    c2 = np.concatenate((p2[:point], p1[point:]))
    return prevent_empty_chromosome(c1, rng), prevent_empty_chromosome(c2, rng)


def double_point_crossover(p1, p2, rng):
    check(p1, p2)
    if len(p1) < 3:
        raise ValueError("Need at least 3 genes for double point crossover")
    a, b = np.sort(rng.choice(np.arange(1, len(p1)), size=2, replace=False))
    c1 = np.concatenate((p1[:a], p2[a:b], p1[b:]))
    c2 = np.concatenate((p2[:a], p1[a:b], p2[b:]))
    return prevent_empty_chromosome(c1, rng), prevent_empty_chromosome(c2, rng)


def uniform_crossover(p1, p2, rng):
    check(p1, p2)
    mask = rng.integers(0, 2, size=len(p1)).astype(bool)
    c1 = np.where(mask, p1, p2)
    c2 = np.where(mask, p2, p1)
    return prevent_empty_chromosome(c1, rng), prevent_empty_chromosome(c2, rng)


CROSSOVER_OPERATORS = {
    "single_point": single_point_crossover,
    "double_point": double_point_crossover,
    "uniform": uniform_crossover,
}
