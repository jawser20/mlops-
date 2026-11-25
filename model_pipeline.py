import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def prepare_data(path="Churn_Modelling.csv", test_size=0.2, random_state=42):
    """Charge et prétraite les données. Retourne X_train, X_test, y_train, y_test."""
    df = pd.read_csv(path)
    df = df.drop(columns=["RowNumber", "CustomerId", "Surname"], errors="ignore")
    df = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=True)
    X = df.drop(columns=["Exited"])
    y = df["Exited"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    scaler = StandardScaler()
    X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_test = pd.DataFrame(scaler.transform(X_test), columns=X.columns)
    return (
        X_train,
        X_test,
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un RandomForest et retourne le modèle."""
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Évalue le modèle et affiche les métriques."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy : {acc:.4f}")
    print(classification_report(y_test, y_pred))
    print("Matrice de confusion :\n", confusion_matrix(y_test, y_pred))
    return acc


def save_model(model, path="model.joblib"):
    """Sauvegarde le modèle avec joblib."""
    joblib.dump(model, path)
    print(f"Modèle sauvegardé : {path}")


def load_model(path="model.joblib"):
    """Charge un modèle sauvegardé."""
    return joblib.load(path)
