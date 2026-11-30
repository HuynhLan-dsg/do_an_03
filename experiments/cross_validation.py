"""
5-Fold Cross Validation

Danh gia:

- Accuracy Mean
- Accuracy Std
- F1 Mean
- F1 Std
"""

import numpy as np

from sklearn.model_selection import KFold

from sklearn.metrics import (
    accuracy_score,
    f1_score
)

from data.tien_xu_ly import (
    load_processed_data
)

from models.decision_tree import (
    DecisionTree
)


# Du lieu
df = load_processed_data()

X = df.drop(
    "num",
    axis=1
).values

y = df["num"].values


# KFold
kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

accuracy_scores = []

f1_scores = []


for train_idx, test_idx in kf.split(X):

    X_train = X[train_idx]
    X_test = X[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    tree = DecisionTree(
        max_depth=5
    )

    tree.fit(
        X_train,
        y_train
    )

    pred = tree.predict(
        X_test
    )

    acc = accuracy_score(
        y_test,
        pred
    )

    f1 = f1_score(
        y_test,
        pred,
        average="weighted"
    )

    accuracy_scores.append(acc)

    f1_scores.append(f1)


print("=" * 50)
print("5-FOLD CROSS VALIDATION")
print("=" * 50)

print("\nAccuracy tung fold:")
print(accuracy_scores)

print("\nF1 tung fold:")
print(f1_scores)

print("\nAccuracy Mean:")
print(
    round(
        np.mean(accuracy_scores),
        4
    )
)

print("\nAccuracy Std:")
print(
    round(
        np.std(accuracy_scores),
        4
    )
)

print("\nF1 Mean:")
print(
    round(
        np.mean(f1_scores),
        4
    )
)

print("\nF1 Std:")
print(
    round(
        np.std(f1_scores),
        4
    )
)