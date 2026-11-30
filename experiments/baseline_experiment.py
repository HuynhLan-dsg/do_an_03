from data.tien_xu_ly import prepare_data

from models.baseline import BaselineModel

X_train, X_test, y_train, y_test = prepare_data()

baseline = BaselineModel()

#logistic regression
acc_lr, f1_lr = (
    baseline.logistic_regression(

        X_train,
        X_test,

        y_train,
        y_test
    )
)

print("LOGISTIC REGRESSION")

print(
    "Accuracy:",
    round(acc_lr,4)
)

print(
    "F1 Score:",
    round(f1_lr,4)
)

# Decision Tree sklearn
acc_dt, f1_dt = (
    baseline.decision_tree_sklearn(

        X_train,
        X_test,

        y_train,
        y_test
    )
)

print("\nSKLEARN DECISION TREE")

print(
    "Accuracy:",
    round(acc_dt,4)
)

print(
    "F1 Score:",
    round(f1_dt,4)
)