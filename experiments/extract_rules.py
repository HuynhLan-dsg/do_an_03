"""
Xuat tat ca luat Decision Tree
ra file TXT de doc va bao cao.
"""

from pathlib import Path

from data.tien_xu_ly import (
    prepare_data,
    load_processed_data
)

from models.decision_tree import DecisionTree


# 1. Lay du lieu
X_train, X_test, y_train, y_test = prepare_data()

# 2. Lay ten dac trung sau One-Hot
df = load_processed_data()

feature_names = df.drop(
    "num",
    axis=1
).columns.tolist()

# 3. Huan luyen cay
tree = DecisionTree(
    max_depth=5
)

tree.fit(
    X_train,
    y_train.values
)

# 4. Lay tat ca luat
rules = tree.get_all_rules(
    feature_names
)

# 5. Tao thu muc ket qua neu chua co
output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

output_file = output_dir / "decision_tree_rules.txt"

# 6. Ghi file
with open(
    output_file,
    "w",
    encoding="utf-8"
) as f:

    f.write("DANH SACH LUAT DECISION TREE\n")
    f.write("=" * 60 + "\n\n")

    f.write(
        f"Tong so luat: {len(rules)}\n"
    )

    f.write(
        "Luu y: Cac nguong duoc tinh tren "
        "du lieu da chuan hoa.\n\n"
    )

    for i, rule in enumerate(rules, start=1):

        f.write(f"LUAT {i}\n")

        for j, condition in enumerate(
            rule["conditions"]
        ):

            prefix = "NEU" if j == 0 else "VA"

            f.write(
                f"  {prefix} {condition}\n"
            )

        f.write(
            f"THI: {rule['conclusion']}\n"
        )

        f.write("-" * 60 + "\n")

print(
    f"Da xuat {len(rules)} luat vao: {output_file}"
)