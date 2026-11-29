import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score


def fitness_function(chromosome,x,y,lambdaVl=0.1):
    selected_features = np.where(np.array(chromosome) == 1)[0]
    
    model = DecisionTreeClassifier(random_state=42)
    X_selected = x.iloc[:, selected_features]
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )
    
    scores = cross_val_score(
        model,
        X_selected,
        y,
        cv=cv,
        scoring="accuracy"
    )
    
    accuracy = scores.mean()
    total_features = len(chromosome)
    selected_count = len(selected_features)
    
    reduction = (
        (total_features - selected_count) / total_features
    ) * 100
    
    fitness = accuracy - lambdaVl * (
        selected_count / total_features
    )
    
    return fitness, accuracy, reduction

