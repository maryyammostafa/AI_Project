
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
#  added precision_score and recall_score
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from .genetic_algorithm import run_ga, SELECTION_OPERATORS
from .crossover_operators import CROSSOVER_OPERATORS
from .mutation import MUTATION_OPERATORS
SEEDS = [0, 1, 2, 3, 4]
POP_SIZE = 30
GENERATIONS = 30

DEFAULTS = {
    "selection": "tournament",
    "crossover": "uniform",
    "mutation": "bit_flip",
    "mutation_rate": 0.02,
    "crossover_rate": 0.8,
    "elitism": 2,
    "lambda_val": 0.1
}

########################################
MUTATION_RATES = {"bit_flip": 0.02, "swap": 0.6, "biased_flip": 0.02}

# Dataset: Wisconsin Diagnostic Breast Cancer (Street, Wolberg, Mangasarian, 1993).
def load_data(path="Data/wdbc.data"):
    df = pd.read_csv(path, header=None)
    features = [
        "radius", "texture", "perimeter", "area", "smoothness",
        "compactness", "concavity", "concave_points",
        "symmetry", "fractal_dimension"
    ]

    columns = ["id", "diagnosis"] + [
        f"{name}_{kind}"
        for kind in ["mean", "se", "worst"]
        for name in features
    ]
    df.columns = columns
    X = df.drop(columns=["id", "diagnosis"])
    y = df["diagnosis"].map({"B": 0, "M": 1})
    return train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

def run_many(X_train, y_train, label, **changes):
    params = {**DEFAULTS, **changes}
    ##############################################
    if "mutation" in changes and "mutation_rate" not in changes:
        params["mutation_rate"] = MUTATION_RATES[changes["mutation"]]
    rows = []
    histories = []

    for seed in SEEDS:
        result = run_ga(
            X_train,
            y_train,
            population_size=POP_SIZE,
            generations=GENERATIONS,
            seed=seed,
            **params
        )
        rows.append({
            "config": label,
            "seed": seed,
            "best_fitness": result["best_fitness"],
            "cv_accuracy": result["best_accuracy"],
            "reduction_pct": result["best_reduction"],
            "n_features": len(result["best_features"]),
            "time_sec": result["time_sec"],
            "evaluations": result["evaluations"]
        })
        histories.append(pd.DataFrame(result["history"]))
    return rows, histories

def run_experiment(X_train, y_train, title, values, param_name, out_dir):
    all_rows = []
    curves = {}
    diversities = {}

    for value in values:
        rows, histories = run_many(
            X_train, y_train, str(value),
            **{param_name: value}
        )
        all_rows.extend(rows)
        curves[str(value)] = np.mean(
            [h["best_fitness"].values for h in histories], axis=0
        )
        diversities[str(value)] = np.mean(
            [h["diversity"].values for h in histories], axis=0
        )
    results = pd.DataFrame(all_rows)
    results.to_csv(f"{out_dir}/{title}.csv", index=False)
    ########################################
    summary = results.groupby("config", sort=False).agg(
        fitness_mean=("best_fitness", "mean"),
        fitness_std=("best_fitness", "std"),
        acc_mean=("cv_accuracy", "mean"),
        acc_std=("cv_accuracy", "std"),
        features_mean=("n_features", "mean"),
        features_std=("n_features", "std"),
        reduction_mean=("reduction_pct", "mean"),
        reduction_std=("reduction_pct", "std"),
        time_mean=("time_sec", "mean")
    ).round(4)

    summary.to_csv(f"{out_dir}/{title}_summary.csv")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    for name, curve in curves.items():
        ax[0].plot(curve, label=name)

    ax[0].set_title(title + " - Best Fitness")
    ax[0].set_xlabel("Generation")
    ax[0].set_ylabel("Fitness")
    ax[0].legend()
    ax[0].grid()

    for name, curve in diversities.items():
        ax[1].plot(curve, label=name)

    ax[1].set_title(title + " - Diversity")
    ax[1].set_xlabel("Generation")
    ax[1].set_ylabel("Diversity")
    ax[1].legend()
    ax[1].grid()

    plt.tight_layout()
    plt.savefig(f"{out_dir}/{title}_plot.png")
    plt.close()

    ###########################################################
    configs = list(summary.index)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].boxplot([results[results["config"] == c]["cv_accuracy"] for c in configs])
    ax[0].set_xticklabels(configs)
    ax[0].set_title(title + " - CV Accuracy")
    ax[1].bar(configs, summary["reduction_mean"], yerr=summary["reduction_std"])
    ax[1].set_title(title + " - Reduction %")
    ax[2].bar(configs, summary["time_mean"])
    ax[2].set_title(title + " - Time (sec)")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/{title}_compare.png")
    plt.close()
    print("\n", title)
    print(summary)
    return summary

def final_evaluation(X_train, X_test, y_train, y_test, best_cfg, out_dir):
    base = DecisionTreeClassifier(random_state=42)
    base.fit(X_train, y_train)
    base_pred = base.predict(X_test)

    rows = [{
        "model": "Baseline",
        "seed": "-",
        "n_features": X_train.shape[1],
        "test_accuracy": accuracy_score(y_test, base_pred),
        ############################
        "test_precision": precision_score(y_test, base_pred),
        "test_recall": recall_score(y_test, base_pred),
        "test_f1": f1_score(y_test, base_pred)
    }]

    for seed in SEEDS:
        result = run_ga(
            X_train,
            y_train,
            population_size=POP_SIZE,
            generations=GENERATIONS,
            seed=seed,
            **best_cfg
        )
        features = result["best_features"]
        ga_model = DecisionTreeClassifier(random_state=42)
        ga_model.fit(X_train[features], y_train)
        pred = ga_model.predict(X_test[features])

        rows.append({
            "model": "GA",
            "seed": seed,
            "n_features": len(features),
            "test_accuracy": accuracy_score(y_test, pred),
            "test_precision": precision_score(y_test, pred),
            "test_recall": recall_score(y_test, pred),
            "test_f1": f1_score(y_test, pred)
        })

        if seed == SEEDS[0]:
            history = pd.DataFrame(result["history"])
            history["best_chromosome"] = history["best_chromosome"].apply(
                lambda x: "".join(map(str, x))
            )
            history.to_csv(f"{out_dir}/generation_history.csv", index=False)
            with open(f"{out_dir}/selected_features.txt", "w") as file:
                file.write("\n".join(features))

            plt.figure(figsize=(7, 4))
            plt.plot(history["best_fitness"], label="Best Fitness")
            plt.plot(history["avg_fitness"], label="Average Fitness")
            plt.xlabel("Generation")
            plt.ylabel("Fitness")
            plt.title("Final GA Run")
            plt.legend()
            plt.grid()
            plt.tight_layout()
            plt.savefig(f"{out_dir}/final_run_plot.png")
            plt.close()

    runs = pd.DataFrame(rows)
    runs.to_csv(f"{out_dir}/final_runs.csv", index=False)

    metrics = ["n_features", "test_accuracy", "test_precision", "test_recall", "test_f1"]
    ga_runs = runs[runs["model"] == "GA"]
    table = pd.DataFrame({
        "Baseline": runs[runs["model"] == "Baseline"][metrics].iloc[0],
        "GA mean": ga_runs[metrics].mean(),
        "GA std": ga_runs[metrics].std()
    }).round(4)

    print("\nFinal Comparison (GA over", len(SEEDS), "seeds)")
    print(table)
    table.to_csv(f"{out_dir}/final_comparison.csv")
    return table

def main(out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)
    X_train, X_test, y_train, y_test = load_data()
    s1 = run_experiment(
        X_train, y_train, "exp1_selection",
        list(SELECTION_OPERATORS), "selection", out_dir
    )
    s2 = run_experiment(
        X_train, y_train, "exp2_crossover",
        list(CROSSOVER_OPERATORS), "crossover", out_dir
    )
    s3 = run_experiment(
        X_train, y_train, "exp3_mutation",
        list(MUTATION_OPERATORS), "mutation", out_dir
    )
    s4 = run_experiment(
        X_train, y_train, "exp4_mutation_rate",
        [0.005, 0.01, 0.02, 0.05, 0.1, 0.2],
        "mutation_rate", out_dir
    )

    s5 = run_experiment(
        X_train, y_train, "exp5_lambda",
        [0.01, 0.05, 0.1, 0.2], "lambda_val", out_dir
    )
    ######################################################
    best_cfg = {
        **DEFAULTS,
        "selection": s1["fitness_mean"].idxmax(),
        "crossover": s2["fitness_mean"].idxmax(),
        "mutation": s3["fitness_mean"].idxmax()
    }
    if best_cfg["mutation"] == "bit_flip":
        best_cfg["mutation_rate"] = float(s4["fitness_mean"].idxmax())
    else:
        best_cfg["mutation_rate"] = MUTATION_RATES[best_cfg["mutation"]]
    print("\nBest Configuration:", best_cfg)
    final_evaluation(
        X_train, X_test, y_train, y_test, best_cfg, out_dir
    )
    print("\nAll results saved in:", out_dir)


if __name__ == "__main__":
    main()
