
import pandas as pd

from src.constants import TARGET, FEATURES, Feature

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression

import joblib
from pathlib import Path


def main():
    # Loading training and testing datasets
    train_data = pd.read_csv('data/processed/train.csv')
    test_data = pd.read_csv('data/processed/test.csv')

    print(f"Training dataset loaded: {train_data.shape}")
    print(f"Testing dataset loaded: {test_data.shape}")

    # Separating features and target
    X_train = train_data[FEATURES]
    y_train = train_data[TARGET]

    X_test = test_data[FEATURES]
    y_test = test_data[TARGET]

    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_test shape: {y_test.shape}")



    # Defining numerical and categorical features
    numerical_features = [
        Feature.TOTAL_AMOUNT.value,
        Feature.SHIPPING_FEE.value,
        Feature.ORDERS_LAST_7_DAYS.value,
        Feature.ORDERS_LAST_30_DAYS.value
    ]

    categorical_features = [
        Feature.CARRIER.value
    ]

    preprocessor = ColumnTransformer(
        transformers=[
         ('categorical', OneHotEncoder(handle_unknown='ignore'), categorical_features)  
        ],
        remainder='passthrough'
    )

    # Fitting and transforming training data
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transforming testing data
    X_test_processed = preprocessor.transform(X_test)

    print(f"Processed X_train shape: {X_train_processed.shape}")
    print(f"Processed X_test shape: {X_test_processed.shape}")


    #Train model

    model = LinearRegression()
    print("Training the model...")
    model.fit(X_train_processed, y_train)

    print("Model training completed.")
    print(f"Model coefficients: {model.coef_}")
    print(f"Model intercept: {model.intercept_}")


    # Displaying feature names and their corresponding coefficients
    feature_names = preprocessor.get_feature_names_out()

    for name, coef in zip(feature_names, model.coef_):
        print(f"Feature: {name}, Coefficient: {coef:.6f}")

    # Exporting the model and preprocessor
    Path("models").mkdir(exist_ok=True)

    joblib.dump(
        {
            "preprocessor": preprocessor,
            "model": model
        },
        "models/shipping_model.joblib")

    print("Model exported successfully.")

    # Making predictions on the test set
    predictions = model.predict(X_test_processed)

    for real, predicted in zip(y_test.head(10), predictions[:10]):
        print(f"Real: {real} hours | Predicted: {predicted:.2f} hours")

if __name__ == "__main__":
    main()
