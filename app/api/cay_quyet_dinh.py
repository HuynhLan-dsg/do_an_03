"""
API xuat cau truc hai cay Decision Tree.

1. Decision Tree khong PCA
2. Decision Tree sau PCA
"""

from fastapi import APIRouter

from data.tien_xu_ly import (
    prepare_data,
    load_processed_data
)

from models.decision_tree import DecisionTree
from models.giam_chieu import PCA


router = APIRouter()


def node_to_dict(node, feature_names):

    # Neu la node la
    if node.value is not None:
        return {
            "type": "leaf",
            "prediction": int(node.value)
        }

    # Neu la node trung gian
    return {
        "type": "decision",

        "feature": feature_names[node.feature],

        "threshold": round(
            float(node.threshold),
            4
        ),

        "left": node_to_dict(
            node.left,
            feature_names
        ),

        "right": node_to_dict(
            node.right,
            feature_names
        )
    }


@router.get("/hai-cay")
def get_two_trees():

    # Lay du lieu
    X_train, X_test, y_train, y_test = prepare_data()

    # Lay ten dac trung
    df = load_processed_data()

    feature_names = df.drop(
        "num",
        axis=1
    ).columns.tolist()

    # ==========================
    # CAY 1: KHONG PCA
    # ==========================

    tree_original = DecisionTree(
        max_depth=5
    )

    tree_original.fit(
        X_train,
        y_train.values
    )

    original_structure = node_to_dict(
        tree_original.root,
        feature_names
    )

    # ==========================
    # CAY 2: CO PCA
    # ==========================

    pca = PCA(
        n_components=16
    )

    X_train_pca = pca.fit_transform(
        X_train
    )

    tree_pca = DecisionTree(
        max_depth=5
    )

    tree_pca.fit(
        X_train_pca,
        y_train.values
    )

    pca_feature_names = [
        f"PC{i+1}"
        for i in range(16)
    ]

    pca_structure = node_to_dict(
        tree_pca.root,
        pca_feature_names
    )

    return {
        "original": original_structure,
        "pca": pca_structure
    }