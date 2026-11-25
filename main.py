"""Point d'entrée CLI pour le pipeline Customer Churn."""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


def main():
    """Exécuter l'entraînement ou l'évaluation."""
    parser = argparse.ArgumentParser(description="Pipeline MLOps Customer Churn")
    parser.add_argument("--data", default="Churn_Modelling.csv")
    parser.add_argument("--model", default="classifier.joblib")
    parser.add_argument(
        "--action",
        choices=["train", "evaluate"],
        default="train",
    )
    args = parser.parse_args()

    x_train, x_test, y_train, y_test = prepare_data(args.data)

    print(f"Données prêtes : train={x_train.shape}, test={x_test.shape}")

    if args.action == "train":
        model = train_model(x_train, y_train)
        evaluate_model(model, x_test, y_test)
        path = save_model(model, args.model)
        print(f"\nModèle sauvegardé : {path}")
    else:
        model = load_model(args.model)
        evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    main()
