import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score


# [PAPER] Yang & Honavar (1998), wrapper approach: every candidate subset is

def fitness_function(chromosome,x,y,lambda_val=0.1):
    selected_features = np.where(np.array(chromosome) == 1)[0]
    total_features = len(chromosome)
    selected_count = len(selected_features)
    

    if len(selected_features) == 0:
        return -1.0, 0.0, 100.0
    

    model = DecisionTreeClassifier(criterion="entropy", random_state=42)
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
    
    reduction = (
        (total_features - selected_count) / total_features
    ) * 100
    
    # [PAPER] Yang & Honavar optimise two criteria together: generalisation
    fitness = accuracy - lambda_val * (
        selected_count / total_features
    )
    
    return fitness, accuracy, reduction

