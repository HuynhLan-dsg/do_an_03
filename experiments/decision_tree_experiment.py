#Huấn luyện Decision Tree trên dataset Heart Disease thật.

"""
Thi nghiem Decision Tree tren
Heart Disease Dataset
"""

from data.tien_xu_ly import prepare_data

from models.decision_tree import DecisionTree

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix
)


# Lay du lieu
X_train, X_test, y_train, y_test = prepare_data()


# Tao model
tree = DecisionTree(
    max_depth=5
)


# Huan luyen
tree.fit(
    X_train,
    y_train.values
)


# Du doan
pred = tree.predict(
    X_test
)


# Danh gia
accuracy = accuracy_score(
    y_test,
    pred
)

f1 = f1_score(
    y_test,
    pred,
    average="weighted"
)

cm = confusion_matrix(
    y_test,
    pred
)


print("========== DECISION TREE ==========")

print("\nAccuracy:")
print(round(accuracy, 4))

print("\nF1 Score:")
print(round(f1, 4))

print("\nConfusion Matrix:")
print(cm)