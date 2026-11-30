import pandas as pd

results = {

    "Model": [
        "Decision Tree",
        "PCA + Decision Tree",
        "Decision Tree sklearn",
        "Logistic Regression"
    ],

    "Accuracy": [
        0.5738,
        0.5246,
        0.5410,
        0.6066
    ],

    "F1 Score": [
        0.5646,
        0.5339,
        0.5280,
        0.5821
    ]

}

df = pd.DataFrame(results)

df.to_csv(
    "results/model_comparison.csv",
    index=False
)

print(
    "Da luu results/model_comparison.csv"
)