from data.tien_xu_ly import prepare_data
from models.giam_chieu import PCA

import matplotlib.pyplot as plt


X_train, X_test, y_train, y_test = prepare_data()


# so thuoc tinh sau one-hot
num_features = X_train.shape[1]

# danh sach k
k_values = list(
    range(2, num_features + 1)
)

# mang luu ket qua
variance = []


# vong lap
for k in k_values:

    pca = PCA(k)

    # huan luyen PCA
    pca.fit(X_train)

    # lay phuong sai tich luy
    cumulative = pca.cumulative_variance()[-1]

    # luu ket qua
    variance.append(cumulative)

    # in ra man hinh
    print(f"k={k}: {cumulative:.4f}")


# ve do thi
plt.figure(figsize=(8, 5))

plt.plot(
    k_values,
    variance,
    marker="o"
)

plt.xlabel("Number of Components (k)")
plt.ylabel("Cumulative Variance")
plt.title("PCA Cumulative Variance")
plt.grid(True)

# luu anh
plt.savefig(
    "results/pca_cumulative_variance.png"
)


# tim best k
best_k = None

for k, v in zip(k_values, variance):

    if v >= 0.95:

        best_k = k

        break


if best_k is not None:

    print(
        f"\nSo component dau tien dat tren 95% variance: {best_k}"
    )

    print(
        f"Ti le variance giu lai: {variance[best_k - 2]:.4f}"
    )

else:

    print(
        "\nKhong co k nao dat 95% variance"
    )


plt.show()