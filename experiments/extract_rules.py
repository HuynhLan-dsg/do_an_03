from data.tien_xu_ly import prepare_data

from models.decision_tree import DecisionTree


X_train, X_test, y_train, y_test = prepare_data()

tree = DecisionTree(
    max_depth=3
)

tree.fit(
    X_train,
    y_train.values
)

tree.extract_rules()