from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

import numpy as np


def train_model(ml_df):
    X = ml_df.drop(columns=["result"])
    y = ml_df["result"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\n=== MODEL ===")
    print(f"Accuracy : {accuracy:.4f}")
    print("\nImportance des variables :")

    for feature, coef in zip(X.columns,np.mean(np.abs(model.coef_), axis=0)):
        print(
            f"{feature:20} {coef:.4f}")

    return model, scaler