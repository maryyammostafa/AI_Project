
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
# added precision_score and recall_score for the final comparison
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

# [CHANGE 1] one mutation rate per operator, so the comparison in exp3 is fair.
# bit_flip at 0.02 changes about 30 * 0.02 = 0.6 bits per chromosome.
# A swap changes about 1 bit when it happens, so its rate must be about 0.6.
MUTATION_RATES = {"bit_flip": 0.02, "swap": 0.6, "biased_flip": 0.02}

# Dataset: Wisconsin Diagnostic Breast Cancer (Street, Wolberg, Mangasarian, 1993).
# The 30 feature names follow the order described in Data/wdbc.names.
# [REVIEW 6] the data path is built from this file's location.
# Before: "Data/wdbc.data" only worked when running from the project root.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_data(path=os.path.join(ROOT, "Data", "wdbc.data")):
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

def run_many(X_train, y_train, label, base=None, **changes):
    # [REVIEW 7] `base` holds the best settings found so far. population_size and
    # generations are now inside params, so an experiment can change them.
    params = {
        "population_size": POP_SIZE,
        "generations": GENERATIONS,
        **DEFAULTS,
        **(base or {}),
        **changes
    }
    # [CHANGE 1] use the operator's own rate unless exp4 sets mutation_rate on purpose
    if "mutation" in changes and "mutation_rate" not in changes:
        params["mutation_rate"] = MUTATION_RATES[changes["mutation"]]
    rows = []
    histories = []

    for seed in SEEDS:
        result = run_ga(X_train, y_train, seed=seed, **params)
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

# [REVIEW 8] `values` can now be a dict {label: settings}, used when one
# experiment changes several settings together (exp6).
def run_experiment(X_train, y_train, title, values, param_name, out_dir, base=None):
    all_rows = []
    curves = {}
    diversities = {}

    for value in values:
        changes = values[value] if isinstance(values, dict) else {param_name: value}
        rows, histories = run_many(
            X_train, y_train, str(value), base,
            **changes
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
    # [CHANGE 2] sort=False keeps the order we wrote, and std columns were added
    # (accuracy, features, reduction) because the project needs metrics across runs.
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

    # [CHANGE 3] loop variable renamed from `values` to `curve` (it hid the function parameter)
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

    # [CHANGE 4] extra figure: boxplot of accuracy, reduction % with std, and time
    configs = list(summary.index)
    # [REVIEW 9] wider figure + rotated labels when the config names are long.
    fig, ax = plt.subplots(1, 3, figsize=(18, 6) if len(configs) > 6 else (15, 4))
    ax[0].boxplot([results[results["config"] == c]["cv_accuracy"] for c in configs])
    ax[0].set_xticklabels(configs)
    ax[0].set_title(title + " - CV Accuracy")
    ax[1].bar(configs, summary["reduction_mean"], yerr=summary["reduction_std"])
    ax[1].set_title(title + " - Reduction %")
    ax[2].bar(configs, summary["time_mean"])
    ax[2].set_title(title + " - Time (sec)")
    if len(configs) > 6:
        for a in ax:
            a.tick_params(axis="x", labelrotation=90)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/{title}_compare.png")
    plt.close()
    print("\n", title)
    print(summary)
    return summary

# [CHANGE 6] the final comparison now runs the best configuration on ALL seeds
# (before: one run with seed 0), reports precision / recall / F1 too,
# and gives mean and std over the seeds. The test set is used only here.
def final_evaluation(X_train, X_test, y_train, y_test, best_cfg, out_dir):
    # [REVIEW 21] same split measure (entropy) for the baseline and the GA model.
    base = DecisionTreeClassifier(criterion="entropy", random_state=42)
    base.fit(X_train, y_train)
    base_pred = base.predict(X_test)

    rows = [{
        "model": "Baseline",
        "seed": "-",
        "n_features": X_train.shape[1],
        "test_accuracy": accuracy_score(y_test, base_pred),
        "test_precision": precision_score(y_test, base_pred),
        "test_recall": recall_score(y_test, base_pred),
        "test_f1": f1_score(y_test, base_pred)
    }]

    for seed in SEEDS:
        # [REVIEW 10] population_size may now come from best_cfg (chosen in exp7).
        cfg = {"population_size": POP_SIZE, "generations": GENERATIONS, **best_cfg}
        result = run_ga(X_train, y_train, seed=seed, **cfg)
        features = result["best_features"]
        ga_model = DecisionTreeClassifier(criterion="entropy", random_state=42)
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
    best_rates = {}
    for name in MUTATION_OPERATORS:
        rates = ([0.1, 0.3, 0.6, 0.8, 1.0] if name == "swap"
                 else [0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
        s4 = run_experiment(
            X_train, y_train, f"exp4_rate_{name}",
            rates, "mutation_rate", out_dir, base={"mutation": name}
        )
        best_rates[name] = float(s4["fitness_mean"].idxmax())

    s3 = run_experiment(
        X_train, y_train, "exp3_mutation",
        {m: {"mutation": m, "mutation_rate": r} for m, r in best_rates.items()},
        None, out_dir
    )

    s5 = run_experiment(
        X_train, y_train, "exp5_lambda",
        [0.01, 0.05, 0.1, 0.2], "lambda_val", out_dir
    )

    good = s5[s5["acc_mean"] >= s5["acc_mean"].max() - 0.005]
    best_lambda = float(good["reduction_mean"].idxmax())

    def top2(summary):
        return list(summary["fitness_mean"].nlargest(2).index)

    combos = {
        f"{sel}+{cro}+{mut}": {
            "selection": sel, "crossover": cro,
            "mutation": mut, "mutation_rate": best_rates[mut]
        }
        for sel in top2(s1) for cro in top2(s2) for mut in top2(s3)
    }
    s6 = run_experiment(
        X_train, y_train, "exp6_combinations",
        combos, None, out_dir, base={"lambda_val": best_lambda}
    )
    best_cfg = {
        **DEFAULTS,
        **combos[s6["fitness_mean"].idxmax()],
        "lambda_val": best_lambda
    }

    s7 = run_experiment(
        X_train, y_train, "exp7_population_size",
        [10, 30, 50], "population_size", out_dir, base=best_cfg
    )
    best_cfg["population_size"] = int(s7["fitness_mean"].idxmax())

    s8 = run_experiment(
        X_train, y_train, "exp8_elitism",
        [0, 1, 2, 4], "elitism", out_dir, base=best_cfg
    )
    best_cfg["elitism"] = int(s8["fitness_mean"].idxmax())

    s9 = run_experiment(
        X_train, y_train, "exp9_survivor",
        ["generational", "mu_plus_lambda", "replace_worse"], "survivor", out_dir, base=best_cfg
    )
    best_cfg["survivor"] = s9["fitness_mean"].idxmax()
    print("\nBest Configuration:", best_cfg)
    final_evaluation(
        X_train, X_test, y_train, y_test, best_cfg, out_dir
    )
    print("\nAll results saved in:", out_dir)


if __name__ == "__main__":
    main()
