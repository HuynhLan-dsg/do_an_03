# tien_xu_ly.py

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# Danh sách cột
COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num"
]


def load_raw_data():
    """
    Đọc dữ liệu gốc
    """

    df = pd.read_csv(
        "data/raw/processed.cleveland.data",
        names=COLUMNS
    )

    return df


def load_processed_data():
    """
    Tiền xử lý dữ liệu:
    - Thay ? thành NaN
    - Chuyển sang số
    - Điền thiếu bằng Median
    """

    df = load_raw_data()

    # thay ? thành NaN
    df = df.replace("?", np.nan)

    # chuyển về số
    df = df.apply(pd.to_numeric)

    # điền Median
    for col in df.columns:
        df[col] = df[col].fillna(
            df[col].median()
        )
    df = pd.get_dummies(
        df,
        columns=[
            "cp",
            "restecg",
            "slope",
            "thal"
        ],
        dtype=int
    )
    return df


def save_processed_data():
    """
    Lưu dữ liệu sau xử lý
    """

    df = load_processed_data()

    df.to_csv(
        "data/processed/heart_processed.csv",
        index=False
    )

    print(
        "Da luu file: data/processed/heart_processed.csv"
    )


def prepare_data(return_preprocessor=False):
    """
    Chuan bi du lieu cho Machine Learning.

    Mac dinh tra ve:
        X_train, X_test, y_train, y_test

    Neu return_preprocessor=True:
        Tra them scaler va feature_names.
    """

    # 1. Lay du lieu da xu ly
    df = load_processed_data()

    # 2. Tach du lieu dau vao va nhan
    X = df.drop("num", axis=1)
    y = df["num"]

    # 3. Luu ten va thu tu cac dac trung
    feature_names = X.columns.tolist()

    # 4. Chia Train/Test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 5. Tao bo chuan hoa
    scaler = StandardScaler()

    # Chi hoc mean va std tren tap train
    X_train_scaled = scaler.fit_transform(X_train)

    # Dung scaler da hoc cho tap test
    X_test_scaled = scaler.transform(X_test)

    # 6. Neu can them thong tin tien xu ly
    if return_preprocessor:
        return (
            X_train_scaled,
            X_test_scaled,
            y_train,
            y_test,
            scaler,
            feature_names
        )

    # 7. Giu nguyen ket qua cho cac file cu
    return (
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test
    )


if __name__ == "__main__":

    df = load_processed_data()

    print("Gia tri thieu:")
    print(df.isnull().sum())

    X_train, X_test, y_train, y_test = prepare_data()

    print("\nTap train va test")

    print(
        "X_train:",
        X_train.shape
    )

    print(
        "X_test:",
        X_test.shape
    )

    print(
        "y_train:",
        y_train.shape
    )

    print(
        "y_test:",
        y_test.shape
    )

    print(
        "\nTrung binh cot dau tien:"
    )

    print(
        round(
            X_train[:, 0].mean(),
            5
        )
    )

    print(
        "\nDo lech chuan cot dau tien:"
    )

    print(
        round(
            X_train[:, 0].std(),
            5
        )
    )

    save_processed_data()
df = load_processed_data()

print("\nDanh sach cot sau One-Hot:")
print(df.columns.tolist())

print("\nKich thuoc du lieu:")
print(df.shape)
