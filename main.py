import os
import argparse

from model_pipeline import evaluate_model, load_model, prepare_data, save_model, telecharger_donnees, train_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true", help="Préparer les données")
    parser.add_argument("--train", action="store_true", help="Entraîner et enregistrer le modèle")
    parser.add_argument("--evaluate", action="store_true", help="Évaluer le modèle enregistré sur le test")
    parser.add_argument("--data", default="data/diabetic_data.csv", help="Fichier brut UCI")
    parser.add_argument("--model", default="model.joblib", help="Fichier du modèle")
    args = parser.parse_args()
    if not (args.prepare or args.train or args.evaluate):
        parser.error("indiquer --prepare, --train ou --evaluate")

    telecharger_donnees(args.data)
    X_train, X_test, y_train, y_test = prepare_data(args.data)
    if args.prepare:
        print(f"Données préparées : train {X_train.shape}, test {X_test.shape}")
    if args.train:
        save_model(train_model(X_train, y_train), args.model)
    if args.evaluate:
        evaluate_model(load_model(args.model), X_test, y_test)


if __name__ == "__main__":
    main()
