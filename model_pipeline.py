import mlflow
import mlflow.sklearn
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


def prepare_data(csv_path):
    """Charge, prépare et sépare les données."""

    df = pd.read_csv(csv_path)

    df = df.drop(columns=[
        "RowNumber", "CustomerId", "Surname", "Geography"
    ])

    df["Gender"] = df["Gender"].map({
        "Female": 0,
        "Male": 1
    })

    X = df.drop(columns=["Exited"])
    y = df["Exited"]

    return train_test_split(
        X, y, test_size=0.2, random_state=1
    )


def train_model(X_train, y_train, n_estimators=100, max_depth=None):
    """Entraîne et retourne le modèle."""

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
    )

    model.fit(X_train, y_train)

    return model


def evaluate_model(model, X_test, y_test):
    """Évalue le modèle et enregistre les résultats dans MLflow."""

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)

    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("Mohamed_Customer_Churn")

    with mlflow.start_run(run_name="RandomForest_Mohamed"):

        # Enregistrement des hyperparamètres
        mlflow.log_param("model", "RandomForestClassifier")
        mlflow.log_param("n_estimators", model.n_estimators)
        mlflow.log_param("random_state", model.random_state)

        # Enregistrement des métriques
        mlflow.log_metric("accuracy", accuracy)

        # Enregistrement du modèle
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            input_example=X_test.head(5)
        )

        # Enregistrement de la matrice de confusion
        mlflow.log_dict(
            {"confusion_matrix": cm.tolist()},
            "confusion_matrix.json"
        )

    print("Accuracy :", accuracy)
    print("MLflow tracking completed successfully")

    return {
        "accuracy": accuracy,
        "confusion_matrix": cm
    }


def save_model(model, path):
    """Sauvegarde le modèle dans un fichier."""

    joblib.dump(model, path)


def load_model(path):
    """Charge le modèle sauvegardé."""

    return joblib.load(path)


def predict(features, model):

    if hasattr(model, "feature_names_in_"):

        columns = list(model.feature_names_in_)
        data = pd.DataFrame([features], columns=columns)

        if data.isnull().any().any():
            raise ValueError("Caractéristiques manquantes")

    else:
        data = [list(features.values())]

    prediction = model.predict(data)

    return prediction[0].item()




def train_and_log(X_train, y_train, X_test, y_test, **params):
    """Entraine le modele et enregistre params, metriques et modele dans MLflow."""
    import mlflow
    import mlflow.sklearn
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
    )

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Churn_Prediction")

    with mlflow.start_run():
        model = train_model(X_train, y_train, **params)

        for name, value in model.get_params().items():
            mlflow.log_param(name, value)

        y_pred = model.predict(X_test)

        mlflow.log_metric("accuracy", accuracy_score(y_test, y_pred))
        mlflow.log_metric("precision", precision_score(y_test, y_pred))
        mlflow.log_metric("recall", recall_score(y_test, y_pred))
        mlflow.log_metric("f1", f1_score(y_test, y_pred))

        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

    return model
