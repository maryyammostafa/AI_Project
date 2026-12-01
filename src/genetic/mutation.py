import numpy as np
from genetic_algorithm import prevent_empty_chromosome


def bit_flip_mutation(chromosome, mutation_rate, rng):
    mutated = chromosome.copy()

    for i in range(len(mutated)):
        if rng.random() < mutation_rate:
            mutated[i] = 1 - mutated[i]

    # Prevent an empty chromosome after mutation
    mutated = prevent_empty_chromosome(mutated, rng)

    return mutated