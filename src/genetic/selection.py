
import numpy as np
from scipy.stats import rankdata


def validate_selection_inputs(population, fitness_scores, num_parents):

    if len(population) == 0:
        raise ValueError("Population cannot be empty")

    fitness_scores = np.asarray(fitness_scores, dtype=float)

    if fitness_scores.ndim != 1:
        raise ValueError("Fitness scores must be a 1D array")

    if len(population) != len(fitness_scores):
        raise ValueError(
            "Population and fitness scores must have the same length"
        )

    if not isinstance(num_parents, (int, np.integer)) or num_parents <= 0:
        raise ValueError("Number of parents must be a positive integer")

    if not np.all(np.isfinite(fitness_scores)):
        raise ValueError("Fitness scores must be finite numbers")

    return fitness_scores


def tournament_selection(
    population,
    fitness_scores,
    num_parents,
    tournament_size,
    rng
):
    fitness_scores = validate_selection_inputs(
        population,
        fitness_scores,
        num_parents
    )

    if (
        not isinstance(tournament_size, (int, np.integer))
        or tournament_size <= 0
        or tournament_size > len(population)
    ):
        raise ValueError("Invalid tournament size")

    selected = []

    for i in range(num_parents):

        candidates = rng.choice(
            len(population),
            size=tournament_size,
            replace=False
        )

        best_candidate = candidates[0]

        for candidate in candidates:
            if fitness_scores[candidate] > fitness_scores[best_candidate]:
                best_candidate = candidate

        selected.append(population[best_candidate].copy())

    return selected


def roulette_selection(
    population,
    fitness_scores,
    num_parents,
    rng
):
    fitness_scores = validate_selection_inputs(
        population,
        fitness_scores,
        num_parents
    )
    if np.min(fitness_scores) < 0:
        fitness_scores = fitness_scores - np.min(fitness_scores)

    total_fitness = np.sum(fitness_scores)

    if total_fitness == 0:
        probabilities = np.ones(len(population)) / len(population)

    else:
        probabilities = fitness_scores / total_fitness

    selected_indices = rng.choice(
        len(population),
        size=num_parents,
        replace=True,
        p=probabilities
    )

    selected = []

    for index in selected_indices:
        selected.append(population[index].copy())

    return selected


def rank_selection(
    population,
    fitness_scores,
    num_parents,
    rng
):
    fitness_scores = validate_selection_inputs(
        population,
        fitness_scores,
        num_parents
    )

    ranks = rankdata(-fitness_scores, method="average")

    weights = 1.0 / ranks
    probabilities = weights / np.sum(weights)

    selected_indices = rng.choice(
        len(population),
        size=num_parents,
        replace=True,
        p=probabilities
    )

    selected = []

    for index in selected_indices:
        selected.append(population[index].copy())

    return selected


SELECTION_OPERATORS = {
    "tournament": tournament_selection,
    "roulette": roulette_selection,
    "rank": rank_selection,
}