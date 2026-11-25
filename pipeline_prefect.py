"""Pipeline MLOps orchestré avec Prefect."""

import argparse
import subprocess  # nosec B404
import sys

from prefect import flow, task

from main import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run_cmd(args):
    """Exécute une commande et lève une erreur en cas d'échec."""
    subprocess.run(args, check=True)  # nosec B603


# ==========================
# 1. Définition des TASKS
# ==========================


@task(name="Installation des dépendances")
def install_dependencies():
    run_cmd([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code (Black)")
def format_code():
    run_cmd([sys.executable, "-m", "black", *FILES])


@task(name="Qualité du code (Flake8)")
def quality_code():
    run_cmd([sys.executable, "-m", "flake8", "--max-line-length=88", *FILES])


@task(name="Sécurité du code (Bandit)")
def security_code():
    run_cmd([sys.executable, "-m", "bandit", "-q", *FILES])


@task(name="Tests unitaires (Pytest)")
def unit_tests():
    run_cmd([sys.executable, "-m", "pytest", "-q", "tests/"])


@task(name="Préparation des données")
def prepare_data_task(data_path):
    return prepare_data(data_path)


@task(name="Entraînement du modèle")
def train_model_task(x_train, y_train):
    return train_model(x_train, y_train)


@task(name="Sauvegarde du modèle")
def save_model_task(model, model_path):
    return save_model(model, model_path)


@task(name="Chargement du modèle")
def load_model_task(model_path):
    return load_model(model_path)


@task(name="Évaluation du modèle", log_prints=True)
def evaluate_model_task(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)


# ==========================
# 2. Définition des FLOWS
# ==========================


@flow(name="install", log_prints=True)
def install_flow():
    install_dependencies()


@flow(name="code", log_prints=True)
def code_flow():
    install_dependencies()
    format_code()
    quality_code()
    security_code()
    unit_tests()


@flow(name="all", log_prints=True)
def all_flow(
    data_path="Churn_Modelling.csv",
    model_path="classifier.joblib",
):
    code_flow()

    x_train, x_test, y_train, y_test = prepare_data_task(data_path)
    model = train_model_task(x_train, y_train)
    save_model_task(model, model_path)
    evaluate_model_task(model, x_test, y_test)


@flow(name="train", log_prints=True)
def train_flow(
    data_path="Churn_Modelling.csv",
    model_path="classifier.joblib",
):
    x_train, _, y_train, _ = prepare_data_task(data_path)
    model = train_model_task(x_train, y_train)
    save_model_task(model, model_path)


@flow(name="evaluate", log_prints=True)
def evaluate_flow(
    data_path="Churn_Modelling.csv",
    model_path="classifier.joblib",
):
    _, x_test, _, y_test = prepare_data_task(data_path)
    model = load_model_task(model_path)
    evaluate_model_task(model, x_test, y_test)


# ==========================
# 3. Lancement en ligne de commande
# ==========================

FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "evaluate": evaluate_flow,
    "code": code_flow,
    "install": install_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", default="all", choices=FLOWS.keys())
    args = parser.parse_args()
    FLOWS[args.flow]()
