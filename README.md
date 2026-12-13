# Feature Selection Using a Genetic Algorithm (Decision Tree) - WDBC

AI310 / CS361 project. A Genetic Algorithm selects a subset of the 30 WDBC features
so that a Decision Tree keeps its accuracy while using fewer features.

## Run
Run everything from the project root folder (the data path is relative):

    pip install -r requirements.txt
    python main.py

All results (CSV files and plots) are saved in `results/`. A full run takes about 45-60 minutes.

GUI: `python gui.py`

## Structure
- `Data/` : WDBC dataset (`wdbc.data`, `wdbc.names`)
- `notebooks/baseline_model.ipynb` : baseline Decision Tree on all 30 features
- `src/genetic/chromosome.py` : binary chromosome, population, non-empty check
- `src/genetic/fitness_function.py` : Decision Tree + 5-fold CV, fitness = accuracy - lambda * (selected / total)
- `src/genetic/selection.py` : roulette, tournament, rank
- `src/genetic/crossover_operators.py` : single-point, two-point, uniform
- `src/genetic/mutation.py` : bit-flip, swap, biased-flip
- `src/genetic/genetic_algorithm.py` : the GA loop (elitism, history, diversity)
- `src/genetic/experiments.py` : experiments 1-9, final comparison on the test set

## Comments in the code
- `# [PAPER]` : design choice taken from Yang & Honavar (1998), "Feature subset selection using a genetic algorithm"
- `# [REVIEW n]` : latest changes, to be reviewed
- `# [CHANGE n]` : modification made in the last update (numbers match the change list)
