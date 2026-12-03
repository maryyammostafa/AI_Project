import numpy as np
from .chromosome import prevent_empty_chromosome


def bit_flip_mutation(chromosome, mutation_rate, rng):
    mutated = np.asarray(chromosome).copy()
    flip = rng.random(len(mutated)) < mutation_rate
    mutated[flip] = 1 - mutated[flip]
    return prevent_empty_chromosome(mutated, rng)


def swap_mutation(chromosome, mutation_rate, rng):
    mutated = np.asarray(chromosome).copy()
    if rng.random() < mutation_rate and len(mutated) > 1:
        i, j = rng.choice(len(mutated), size=2, replace=False)
        mutated[i], mutated[j] = mutated[j], mutated[i]
    return prevent_empty_chromosome(mutated, rng)


def biased_flip_mutation(chromosome, mutation_rate, rng, shrink_bias=2.0):
    mutated = np.asarray(chromosome).copy()
    rates = np.where(mutated == 1, min(1.0, mutation_rate * shrink_bias), mutation_rate)
    flip = rng.random(len(mutated)) < rates
    mutated[flip] = 1 - mutated[flip]
    return prevent_empty_chromosome(mutated, rng)


MUTATION_OPERATORS = {
    "bit_flip": bit_flip_mutation,
    "swap": swap_mutation,
    "biased_flip": biased_flip_mutation,
}
