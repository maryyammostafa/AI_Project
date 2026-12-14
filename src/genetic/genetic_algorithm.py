
import time
import numpy as np
from .chromosome import create_population, prevent_empty_chromosome
from .fitness_function import fitness_function
from .crossover_operators import CROSSOVER_OPERATORS
from .mutation import MUTATION_OPERATORS
from .selection import SELECTION_OPERATORS

def select_parents(selection, population, fitnesses, num_parents, rng):
    operator = SELECTION_OPERATORS[selection]
    if selection == "tournament":
        return operator(population, fitnesses, num_parents, 2, rng)
    return operator(population, fitnesses, num_parents, rng)

# Yang & Honavar (1998) use a GA to search for the feature subset

def run_ga(
    X,
    y,
    selection="tournament",
    crossover="uniform",
    mutation="bit_flip",
    population_size=30,
    generations=30,
    crossover_rate=0.8,
    mutation_rate=0.02,
    elitism=2,
    lambda_val=0.1,
    seed=42,
    verbose=False,

    survivor="generational"
):

    if generations < 1:
        raise ValueError("generations must be at least 1")
    if population_size < 2:
        raise ValueError("population_size must be at least 2")
    if not 0 <= elitism < population_size:
        raise ValueError("elitism must be between 0 and population_size - 1")
    if not (0 <= crossover_rate <= 1 and 0 <= mutation_rate <= 1):
        raise ValueError("crossover_rate and mutation_rate must be between 0 and 1")
    if lambda_val < 0:
        raise ValueError("lambda_val can not be negative")
    if selection not in SELECTION_OPERATORS:
        raise ValueError(f"unknown selection: {selection}")
    if crossover not in CROSSOVER_OPERATORS:
        raise ValueError(f"unknown crossover: {crossover}")
    if mutation not in MUTATION_OPERATORS:
        raise ValueError(f"unknown mutation: {mutation}")
    if survivor not in ("generational", "mu_plus_lambda", "replace_worse"):
        raise ValueError(f"unknown survivor selection: {survivor}")

    start = time.time()
    rng = np.random.default_rng(seed)

    feature_names = list(X.columns)
    n_features = len(feature_names)

    population = create_population(population_size, n_features, rng)

    crossover_fn = CROSSOVER_OPERATORS[crossover]
    mutation_fn = MUTATION_OPERATORS[mutation]

    cache = {}
    history = []
    best_overall = None

    def evaluate(chromosome):
        key = tuple(chromosome)

        if key not in cache:
            cache[key] = fitness_function(chromosome, X, y, lambda_val)

        return cache[key]

    for gen in range(generations):

        results = [evaluate(c) for c in population]

        fitnesses = np.array([r[0] for r in results])
        accuracies = np.array([r[1] for r in results])
        reductions = np.array([r[2] for r in results])

        best_index = np.argmax(fitnesses)
        best_chromosome = population[best_index].copy()

        if best_overall is None or fitnesses[best_index] > best_overall[0]:
            best_overall = (
                fitnesses[best_index],
                accuracies[best_index],
                reductions[best_index],
                best_chromosome.copy()
            )

        diversity = np.mean(
            np.array(population) != np.round(np.mean(population, axis=0))
        )

        history.append({
            "generation": gen,
            "best_fitness": float(fitnesses[best_index]),
            "avg_fitness": float(np.mean(fitnesses)),
            "best_accuracy": float(accuracies[best_index]),
            "best_reduction": float(reductions[best_index]),
            "best_n_features": int(np.sum(best_chromosome)),
            "diversity": float(diversity),
            "best_chromosome": best_chromosome.copy()
        })

        if verbose:
            print(
                f"Generation {gen}: "
                f"Best Fitness = {fitnesses[best_index]:.4f}"
            )

        if gen == generations - 1:
            break

        order = np.argsort(fitnesses)[::-1]

        n_elites = elitism if survivor == "generational" else 0
        new_population = [
            population[i].copy()
            for i in order[:n_elites]
        ]

        needed = population_size - len(new_population)
        num_parents = needed + (needed % 2)

        parents = select_parents(
            selection, population, fitnesses, num_parents, rng
        )

        for i in range(0, num_parents, 2):

            if len(new_population) >= population_size:
                break

            p1 = parents[i]
            p2 = parents[i + 1]

            if rng.random() < crossover_rate:
                c1, c2 = crossover_fn(p1, p2, rng)
            else:
                c1, c2 = p1.copy(), p2.copy()

            c1 = mutation_fn(c1, mutation_rate, rng)
            c2 = mutation_fn(c2, mutation_rate, rng)

            c1 = prevent_empty_chromosome(c1, rng)
            c2 = prevent_empty_chromosome(c2, rng)

            new_population.append(c1)

            if len(new_population) < population_size:
                new_population.append(c2)

        if survivor == "mu_plus_lambda":
            merged = population + new_population
            merged_fitness = np.array([evaluate(c)[0] for c in merged])
            best_first = np.argsort(merged_fitness)[::-1][:population_size]
            new_population = [merged[i] for i in best_first]

        if survivor == "replace_worse":
            current = [c.copy() for c in population]
            for child in new_population:
                child_fitness = evaluate(child)[0]
                current_fitness = np.array([evaluate(c)[0] for c in current])
                for i in np.argsort(current_fitness)[::-1]:
                    if current_fitness[i] < child_fitness:
                        current[i] = child
                        break
            new_population = current

        population = new_population

    best_fitness, best_accuracy, best_reduction, best_chromosome = best_overall

    best_features = [
        feature_names[i]
        for i in range(n_features)
        if best_chromosome[i] == 1
    ]

    return {
        "best_chromosome": best_chromosome,
        "best_fitness": float(best_fitness),
        "best_accuracy": float(best_accuracy),
        "best_reduction": float(best_reduction),
        "best_features": best_features,
        "history": history,
        "evaluations": len(cache),
        "time_sec": time.time() - start
    }
