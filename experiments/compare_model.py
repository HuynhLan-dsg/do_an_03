"""
So sanh:

1. Decision Tree

2. PCA + Decision Tree
"""

from data.tien_xu_ly import prepare_data

from models.decision_tree import DecisionTree

from models.giam_chieu import PCA

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix
)


# ==========================
# Du lieu
# ==========================

X_train, X_test, y_train, y_test = prepare_data()


# ==========================
# Model 1:
# Decision Tree
# ==========================

tree = DecisionTree(
    max_depth=5
)

tree.fit(
    X_train,
    y_train.values
)

pred_tree = tree.predict(
    X_test
)

acc_tree = accuracy_score(
    y_test,
    pred_tree
)

f1_tree = f1_score(
    y_test,
    pred_tree,
    average="weighted"
)

cm_tree = confusion_matrix(
    y_test,
    pred_tree
)


# ==========================
# Model 2:
# PCA + Decision Tree
# ==========================

pca = PCA(
    n_components=16
)

X_train_pca = pca.fit_transform(
    X_train
)

X_test_pca = pca.transform(
    X_test
)

tree_pca = DecisionTree(
    max_depth=5
)

tree_pca.fit(
    X_train_pca,
    y_train.values
)

pred_tree_pca = tree_pca.predict(
    X_test_pca
)

acc_tree_pca = accuracy_score(
    y_test,
    pred_tree_pca
)

f1_tree_pca = f1_score(
    y_test,
    pred_tree_pca,
    average="weighted"
)

cm_tree_pca = confusion_matrix(
    y_test,
    pred_tree_pca
)


# ==========================
# Ket qua
# ==========================

print("=" * 50)
print("SO SANH MO HINH")
print("=" * 50)

print("\nDecision Tree")

print("Accuracy:")
print(round(acc_tree, 4))

print("F1 Score:")
print(round(f1_tree, 4))

print("\nConfusion Matrix:")
print(cm_tree)

print("\n" + "=" * 50)

print("\nPCA + Decision Tree")

print("Accuracy:")
print(round(acc_tree_pca, 4))

print("F1 Score:")
print(round(f1_tree_pca, 4))

print("\nConfusion Matrix:")
print(cm_tree_pca)
