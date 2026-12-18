# Feature Selection Using Genetic Algorithms

A Genetic Algorithm (GA) based feature selection system that identifies an optimal subset of features for a **Decision Tree Classifier**, using the Breast Cancer Wisconsin Diagnostic dataset.

The main objective is to reduce the number of input features while maintaining strong classification performance.

## Academic Project

This project was developed as part of the **Introduction to Artificial Intelligence (AI)** course at the university, as an academic application of Genetic Algorithms in machine learning and feature selection.

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [How It Works](#how-it-works)
- [Genetic Algorithm](#genetic-algorithm)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Running the Application](#running-the-application)
- [GUI Features](#gui-features)
- [Evaluation](#evaluation)
- [Technologies Used](#technologies-used)

## Project Overview

Feature selection is an important step in machine learning. Removing irrelevant or redundant features can simplify a model, reduce computational cost, and improve interpretability.

In this project, a Genetic Algorithm searches for an effective subset of features to train a Decision Tree Classifier.

Each candidate solution (chromosome) is represented as a binary vector:

- `1` means the feature is selected.
- `0` means the feature is excluded.

The algorithm evaluates each subset based on classification accuracy and the number of selected features.

## Dataset

**Breast Cancer Wisconsin Diagnostic (WDBC)**

The dataset contains measurements computed from digitized images of breast mass samples.

| Property | Value |
|---|---:|
| Total Samples | 569 |
| Original Features | 30 |
| Classes | 2 |
| Benign | 0 |
| Malignant | 1 |

The ID column is excluded because it identifies samples rather than providing predictive information.

### Data Preparation

- The dataset is divided into 80% training data and 20% testing data.
- Stratified splitting preserves the class distribution in both sets.
- The Genetic Algorithm uses only the training set during feature selection.
- The test set is kept separate for final model evaluation.

## How It Works

The system follows these main steps:

1. Load and prepare the dataset.
2. Split the data into training and testing sets.
3. Generate an initial population of random chromosomes.
4. Evaluate each chromosome using a Decision Tree and 5-fold Stratified Cross-Validation.
5. Select parent chromosomes.
6. Apply crossover to generate offspring.
7. Apply mutation to introduce variation.
8. Apply survivor selection to form the next generation.
9. Repeat the process until the specified number of generations is completed.
10. Return the best feature subset and evaluate it on the test set.

## Genetic Algorithm

### 1. Fitness Function

The fitness function balances classification accuracy and feature reduction.

\[
Fitness = Accuracy - \lambda \times
\frac{SelectedFeatures}{TotalFeatures}
\]

Where:

- **Accuracy:** Mean cross-validation accuracy.
- **Selected Features:** Number of features included in the chromosome.
- **Total Features:** 30.
- **Lambda (λ):** Controls the penalty for selecting more features.

A higher fitness value indicates a better balance between classification performance and feature reduction.

### 2. Selection Methods

Three parent selection methods are implemented:

- **Tournament Selection:** Randomly selects individuals and chooses the best one.
- **Roulette Wheel Selection:** Gives individuals selection probabilities proportional to their fitness.
- **Rank Selection:** Assigns selection probabilities according to individuals' fitness rankings.

### 3. Crossover Operators

Crossover combines genetic information from two parent chromosomes.

- **Single-Point Crossover**
- **Double-Point Crossover**
- **Uniform Crossover**

### 4. Mutation Operators

Mutation introduces changes to chromosomes to maintain population diversity.

- **Bit-Flip Mutation:** Flips individual genes with a specified probability.
- **Swap Mutation:** Exchanges the values of two randomly selected genes.
- **Biased-Flip Mutation:** Uses different probabilities for selected and unselected features, encouraging smaller feature subsets.

### 5. Survivor Strategies

The project implements three strategies for forming the next generation:

- **Generational:** Replaces the previous population with offspring while preserving the best individuals through elitism.
- **Mu + Lambda:** Combines parents and offspring, then keeps the best individuals.
- **Replace Worse:** A child replaces an existing individual if its fitness is higher, following the replacement order implemented in the project.

### 6. Additional Parameters

The algorithm allows users to configure:

- Population Size
- Number of Generations
- Selection Method
- Crossover Operator and Rate
- Mutation Operator and Rate
- Elitism
- Lambda (Feature Reduction Weight)
- Survivor Strategy
- Random Seed

The random seed makes experiments reproducible when the same data, configuration, and software environment are used.

## Project Structure

```text
FeatureSelection/
│
├── data/
│   ├── wdbc.data
│   └── wdbc.names
│
├── gui/
│   └── app.py
│
├── notebooks/
│   └── baseline_model.ipynb
│
├── report/
│   └── Report.docx
│
├── results/
│   └── (all experiment results, evaluation outputs, and plots)
│
├── src/
│   └── genetic/
│       ├── __init__.py
│       ├── chromosome.py
│       ├── fitness_function.py
│       ├── selection.py
│       ├── crossover_operators.py
│       ├── mutation.py
│       ├── genetic_algorithm.py
│       └── experiments.py
│
├── README.md
│
├── main.py
│
└── requirements.txt
```

## Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd FeatureSelection
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**

```bash
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install numpy pandas scikit-learn streamlit matplotlib
```

### 4. Add the Dataset

Place the WDBC dataset file inside:

```text
data/wdbc.data
```

## Running the Application

From the project root directory, run:

```bash
streamlit run gui/app.py
```

The application will open in your browser.

## GUI Features

The Streamlit interface provides:

- Dataset information and preview.
- Class distribution visualization.
- Configurable Genetic Algorithm parameters.
- Interactive execution of the Genetic Algorithm.
- Best fitness and cross-validation accuracy.
- Feature reduction percentage.
- Selected feature names.
- Fitness convergence and population diversity plots.
- Final performance comparison between the baseline and GA-based Decision Tree models.

## Evaluation

The project compares two Decision Tree models:

**Baseline Model**
- Trained using all 30 original features.

**GA-Based Model**
- Trained using only the features selected by the Genetic Algorithm.

Both models use the same training and testing split.

The evaluation includes:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

The test set is reserved for final evaluation and is not used during the Genetic Algorithm's feature selection process.

The project also includes experiments to compare selection methods, crossover operators, mutation operators, mutation rates, lambda values, population sizes, elitism values, and survivor strategies across multiple random seeds.

## Technologies Used

- **Python** – Main programming language.
- **NumPy** – Numerical operations and chromosome manipulation.
- **Pandas** – Dataset loading and data preparation.
- **Scikit-learn** – Decision Tree classification and cross-validation.
- **Streamlit** – Interactive web-based GUI.
- **Matplotlib** – Experiment visualization.

---

**Feature Selection Using Genetic Algorithms**

*Reducing dimensionality while maintaining classification performance.*
