# Logistic Regression
# Sklearn Decision Tree
#So sánh mô hình tự viết với các mô hình chuẩn của scikit-learn.
"""
Baseline Models

1. Logistic Regression

2. Decision Tree sklearn
"""

from sklearn.linear_model import LogisticRegression

from sklearn.tree import (
    DecisionTreeClassifier
)

from sklearn.metrics import (
    accuracy_score,
    f1_score
)


class BaselineModel:

    def logistic_regression(

        self,

        X_train,
        X_test,

        y_train,
        y_test

    ):

        model = LogisticRegression(
            max_iter=1000
        )

        model.fit(
            X_train,
            y_train
        )

        pred = model.predict(
            X_test
        )

        accuracy = accuracy_score(
            y_test,
            pred
        )

        f1 = f1_score(
            y_test,
            pred,
            average="weighted"
        )

        return accuracy, f1


    def decision_tree_sklearn(

        self,

        X_train,
        X_test,

        y_train,
        y_test

    ):

        model = DecisionTreeClassifier(
            max_depth=5,
            random_state=42
        )

        model.fit(
            X_train,
            y_train
        )

        pred = model.predict(
            X_test
        )

        accuracy = accuracy_score(
            y_test,
            pred
        )

        f1 = f1_score(
            y_test,
            pred,
            average="weighted"
        )

        return accuracy, f1