import sys
from pathlib import Path

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

PROJECT_PATH = Path(__file__).resolve().parents[1]

if str(PROJECT_PATH) not in sys.path:
    sys.path.insert(0, str(PROJECT_PATH))

from src.genetic.genetic_algorithm import run_ga

st.set_page_config(
    page_title="GA Feature Selection",
    page_icon="🧬",
    layout="wide"
)

st.title("🧬 Feature Selection Using Genetic Algorithms")

st.markdown(
    """
    This project uses a **Genetic Algorithm (GA)** to select an
    optimal subset of features for a **Decision Tree Classifier**.

    The main objective is to reduce the number of input features
    while maintaining strong classification performance.
    """
)

st.divider()

st.header("1. Dataset Information")

DATA_PATH = PROJECT_PATH / "data" / "wdbc.data"

if not DATA_PATH.exists():
    st.error(f"Dataset file not found: {DATA_PATH}")
    st.stop()

features = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave_points",
    "symmetry", "fractal_dimension"
]

columns = (
    ["ID", "Diagnosis"]
    + [
        f"{name}_{kind}"
        for kind in ["mean", "se", "worst"]
        for name in features
    ]
)

df = pd.read_csv(
    DATA_PATH,
    header=None,
    names=columns
)

st.write("**Dataset:** Breast Cancer Wisconsin Diagnostic (WDBC)")

col1, col2, col3 = st.columns(3)

col1.metric("Total Samples", f"{df.shape[0]:,}")
col2.metric("Total Features", df.shape[1] - 2)
col3.metric("Classes", df["Diagnosis"].nunique())

st.subheader("Class Distribution")

class_counts = (
    df["Diagnosis"]
    .value_counts()
    .rename(index={
        "B": "Benign",
        "M": "Malignant"
    })
)

st.bar_chart(class_counts, horizontal=True)

st.subheader("Dataset Preview")

st.dataframe(
    df.drop(columns=["ID"]).head(),
    use_container_width=True
)

st.caption(
    "The ID column is excluded because it identifies samples "
    "and is not a predictive feature."
)

st.divider()

X = df.drop(columns=["ID", "Diagnosis"])

y = df["Diagnosis"].map({
    "B": 0,
    "M": 1
})

if y.isna().any():
    st.error("The dataset contains unknown diagnosis labels.")
    st.stop()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

st.header("2. Data Preparation")

prep_col1, prep_col2, prep_col3 = st.columns(3)

prep_col1.metric("Training Samples", f"{len(X_train):,}")
prep_col2.metric("Testing Samples", f"{len(X_test):,}")
prep_col3.metric("Train/Test Split", "80% / 20%")

st.caption(
    "Stratified splitting preserves the class distribution in both sets. "
    "The Genetic Algorithm uses only the training set for feature selection."
)

st.header("3. Genetic Algorithm Configuration")

col1, col2 = st.columns(2)

with col1:

    population_size = st.number_input(
        "Population Size",
        min_value=10,
        max_value=100,
        value=30,
        step=5
    )

    generations = st.number_input(
        "Number of Generations",
        min_value=10,
        max_value=100,
        value=30,
        step=5
    )

    selection = st.selectbox(
        "Selection Method",
        options=[
            "tournament",
            "roulette",
            "rank"
        ]
    )

    crossover = st.selectbox(
        "Crossover Operator",
        options=[
            "uniform",
            "single_point",
            "double_point"
        ]
    )

    mutation = st.selectbox(
        "Mutation Operator",
        options=[
            "bit_flip",
            "swap",
            "biased_flip"
        ]
    )

    elitism = st.number_input(
        "Elitism",
        min_value=0,
        max_value=int(population_size) - 1,
        value=min(2, int(population_size) - 1),
        step=1
    )

with col2:

    crossover_rate = st.slider(
        "Crossover Rate",
        min_value=0.0,
        max_value=1.0,
        value=0.8,
        step=0.05
    )

    if mutation == "swap":

        mutation_rate = st.slider(
            "Mutation Rate (Swap)",
            min_value=0.1,
            max_value=1.0,
            value=0.6,
            step=0.1,
            key="swap_mutation_rate"
        )

        st.caption(
            "For Swap, the rate is the probability of applying "
            "one swap operation to a chromosome."
        )

    else:

        mutation_rate = st.slider(
            "Mutation Rate",
            min_value=0.005,
            max_value=0.20,
            value=0.02,
            step=0.005,
            format="%.3f",
            key="bit_mutation_rate"
        )

        st.caption(
            "For Bit-Flip and Biased-Flip, the rate controls "
            "the mutation probability of each gene."
        )

    lambda_val = st.slider(
        "Lambda (Feature Reduction Weight)",
        min_value=0.0,
        max_value=1.0,
        value=0.1,
        step=0.01
    )

    survivor = st.selectbox(
        "Survivor Strategy",
        options=[
            "generational",
            "mu_plus_lambda",
            "replace_worse"
        ],
        format_func=lambda value: {
            "generational": "Generational",
            "mu_plus_lambda": "Mu + Lambda",
            "replace_worse": "Replace Worse"
        }[value]
    )

    seed = st.number_input(
        "Random Seed",
        min_value=0,
        max_value=999999,
        value=42,
        step=1
    )

if survivor == "mu_plus_lambda":
    st.info(
        "Mu + Lambda selects the best individuals from the combined "
        "parent and offspring populations. The Elitism parameter "
        "is not used by this strategy."
    )

elif survivor == "replace_worse":
    st.info(
        "Replace Worse compares each offspring with the current "
        "population and replaces a weaker individual when the "
        "offspring has higher fitness."
    )

st.subheader("Configuration Summary")

summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)

summary_col1.metric("Population Size", int(population_size))
summary_col2.metric("Generations", int(generations))
summary_col3.metric("Mutation Rate", f"{mutation_rate:.3f}")
summary_col4.metric("Lambda", f"{lambda_val:.2f}")

summary_col5, summary_col6, summary_col7 = st.columns(3)

summary_col5.metric("Crossover Rate", f"{crossover_rate:.2f}")
summary_col6.metric("Elitism", int(elitism))
summary_col7.metric("Random Seed", int(seed))

if st.button("Run Genetic Algorithm", type="primary"):

    st.session_state.pop("ga_result", None)
    st.session_state.pop("ga_config", None)

    try:

        with st.spinner(
            "Running Genetic Algorithm... "
            "Please wait while the feature subsets are evaluated."
        ):

            result = run_ga(
                X_train,
                y_train,
                selection=selection,
                crossover=crossover,
                mutation=mutation,
                population_size=int(population_size),
                generations=int(generations),
                crossover_rate=crossover_rate,
                mutation_rate=mutation_rate,
                elitism=int(elitism),
                lambda_val=lambda_val,
                seed=int(seed),
                verbose=False,
                survivor=survivor
            )

            st.session_state["ga_result"] = result

            st.session_state["ga_config"] = {
                "selection": selection,
                "crossover": crossover,
                "mutation": mutation,
                "population_size": int(population_size),
                "generations": int(generations),
                "crossover_rate": crossover_rate,
                "mutation_rate": mutation_rate,
                "elitism": int(elitism),
                "lambda_val": lambda_val,
                "survivor": survivor,
                "seed": int(seed)
            }

        st.success("Genetic Algorithm completed successfully!")

    except Exception as e:

        st.error(f"An error occurred: {e}")

if "ga_result" in st.session_state:

    result = st.session_state["ga_result"]
    used_config = st.session_state["ga_config"]

    selected_features = result["best_features"]

    total_features = X.shape[1]
    selected_count = len(selected_features)

    reduction_pct = (
        (total_features - selected_count) / total_features
    ) * 100

    st.divider()

    st.header("4. Genetic Algorithm Results")

    st.subheader("Best Solution")

    result_col1, result_col2, result_col3, result_col4 = st.columns(4)

    result_col1.metric(
        "Best Fitness",
        f"{result['best_fitness']:.4f}"
    )

    result_col2.metric(
        "CV Accuracy",
        f"{result['best_accuracy'] * 100:.2f}%"
    )

    result_col3.metric(
        "Feature Reduction",
        f"{reduction_pct:.2f}%"
    )

    result_col4.metric(
        "Execution Time",
        f"{result['time_sec']:.2f} sec"
    )

    st.write(
        f"**Selected Features:** {selected_count} / {total_features}"
    )

    st.progress(
        selected_count / total_features,
        text=f"{selected_count} features selected out of {total_features}"
    )

    st.caption(
        "Feature reduction is calculated as "
        "(Total Features - Selected Features) / Total Features × 100."
    )

    st.subheader("Selected Features")

    selected_features_df = pd.DataFrame({
        "No.": range(1, selected_count + 1),
        "Feature Name": selected_features
    })

    st.dataframe(
        selected_features_df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("GA Convergence")

    history_df = pd.DataFrame(result["history"])

    fitness_col, diversity_col = st.columns(2)

    with fitness_col:

        st.write("**Fitness Over Generations**")

        st.line_chart(
            history_df.set_index("generation")[
                ["best_fitness", "avg_fitness"]
            ],
            height=250
        )

    with diversity_col:

        st.write("**Population Diversity**")

        st.line_chart(
            history_df.set_index("generation")[
                ["diversity"]
            ],
            height=250
        )

    st.caption(
        "Best Fitness shows the quality of the best solution found. "
        "Average Fitness shows the population's average quality. "
        "Diversity indicates how much the chromosomes differ across the population."
    )

    st.subheader("Configuration Used")

    config_df = pd.DataFrame(
        [
            ("Selection Method", used_config["selection"]),
            ("Crossover Operator", used_config["crossover"]),
            ("Mutation Operator", used_config["mutation"]),
            ("Population Size", used_config["population_size"]),
            ("Generations", used_config["generations"]),
            ("Crossover Rate", used_config["crossover_rate"]),
            ("Mutation Rate", used_config["mutation_rate"]),
            ("Lambda", used_config["lambda_val"]),
            ("Elitism", used_config["elitism"]),
            ("Survivor Strategy", used_config["survivor"]),
            ("Random Seed", used_config["seed"])
        ],
        columns=["Parameter", "Value"]
    )

    st.dataframe(
        config_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.header("5. Test Set Evaluation")

    st.markdown(
        """
        The final evaluation compares two Decision Tree models:

        - **Baseline:** trained using all 30 original features.
        - **GA-Based Model:** trained using only the features selected by the GA.

        Both models use the same training and testing split.
        Both models use the Gini criterion.
        """
    )

    baseline_model = DecisionTreeClassifier(
        criterion="gini",
        random_state=42
    )

    baseline_model.fit(
        X_train,
        y_train
    )

    baseline_predictions = baseline_model.predict(
        X_test
    )

    ga_model = DecisionTreeClassifier(
        criterion="gini",
        random_state=42
    )

    ga_model.fit(
        X_train[selected_features],
        y_train
    )

    ga_predictions = ga_model.predict(
        X_test[selected_features]
    )

    def calculate_metrics(y_true, y_pred):

        return {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(
                y_true,
                y_pred,
                zero_division=0
            ),
            "Recall": recall_score(
                y_true,
                y_pred,
                zero_division=0
            ),
            "F1-Score": f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
        }

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_predictions
    )

    ga_metrics = calculate_metrics(
        y_test,
        ga_predictions
    )

    st.subheader("Performance Comparison")

    comparison_df = pd.DataFrame(
        [
            baseline_metrics,
            ga_metrics
        ],
        index=[
            "Baseline (All Features)",
            "GA (Selected Features)"
        ]
    )

    styled_comparison = (
        comparison_df.style
        .format("{:.2%}")
        .background_gradient(cmap="YlGnBu", axis=None)
    )

    st.dataframe(
        styled_comparison,
        use_container_width=True
    )

    st.subheader("Confusion Matrices")

    baseline_cm = confusion_matrix(
        y_test,
        baseline_predictions,
        labels=[0, 1]
    )

    ga_cm = confusion_matrix(
        y_test,
        ga_predictions,
        labels=[0, 1]
    )

    cm_col1, cm_col2 = st.columns(2)

    with cm_col1:

        st.write("**Baseline Decision Tree**")

        baseline_cm_df = pd.DataFrame(
            baseline_cm,
            index=["Actual Benign", "Actual Malignant"],
            columns=["Predicted Benign", "Predicted Malignant"]
        )

        st.dataframe(
            baseline_cm_df.style.background_gradient(
                cmap="Blues",
                axis=None
            ),
            use_container_width=True
        )

    with cm_col2:

        st.write("**GA Decision Tree**")

        ga_cm_df = pd.DataFrame(
            ga_cm,
            index=["Actual Benign", "Actual Malignant"],
            columns=["Predicted Benign", "Predicted Malignant"]
        )

        st.dataframe(
            ga_cm_df.style.background_gradient(
                cmap="Blues",
                axis=None
            ),
            use_container_width=True
        )

    st.caption(
        "Rows represent actual classes, while columns represent predicted classes. "
        "Malignant is the positive class (1)."
    )

    st.subheader("Results Interpretation")

    baseline_accuracy = baseline_metrics["Accuracy"]
    ga_accuracy = ga_metrics["Accuracy"]

    baseline_recall = baseline_metrics["Recall"]
    ga_recall = ga_metrics["Recall"]

    accuracy_difference = (
        ga_accuracy - baseline_accuracy
    ) * 100

    recall_difference = (
        ga_recall - baseline_recall
    ) * 100

    interpretation_col1, interpretation_col2 = st.columns(2)

    interpretation_col1.metric(
        "Accuracy Difference",
        f"{accuracy_difference:+.2f} pp"
    )

    interpretation_col2.metric(
        "Malignant Recall Difference",
        f"{recall_difference:+.2f} pp"
    )

    if ga_accuracy > baseline_accuracy:

        st.success(
            "The GA-based model achieved higher test accuracy "
            "than the baseline model."
        )

    elif ga_accuracy < baseline_accuracy:

        st.warning(
            "The GA-based model achieved lower test accuracy "
            "than the baseline model."
        )

    else:

        st.info(
            "Both models achieved the same test accuracy."
        )

    if ga_recall < baseline_recall:

        st.warning(
            """
            The GA-based model has lower malignant recall.
            This means it correctly identifies fewer actual malignant cases
            than the baseline model.

            This tradeoff is important in medical classification,
            where missing a malignant case can be particularly serious.
            """
        )

    elif ga_recall > baseline_recall:

        st.success(
            "The GA-based model improved malignant recall "
            "compared with the baseline."
        )

    else:

        st.info(
            "Both models achieved the same malignant recall."
        )

    st.caption(
        """
        Metric definitions:
        Accuracy measures overall correct predictions.
        Precision measures how many predicted malignant cases were actually malignant.
        Recall measures how many actual malignant cases were correctly identified.
        F1-Score is the harmonic mean of Precision and Recall.
        """
    )

    st.divider()

    st.caption(
        "Feature Selection Using Genetic Algorithms | "
        "Breast Cancer Wisconsin Diagnostic Dataset"
    )
