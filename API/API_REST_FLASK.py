# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

from flask import Flask, request, jsonify
import numpy as np
import pickle
import os

# 1. Chargement du scaler + modèle
# Chemin absolu du dossier où se trouve API_REST_FLASK.py
CURRENT_DIR = os.path.dirname(__file__)

# Chemin du dossier Model
MODEL_DIR = os.path.join(CURRENT_DIR, "..", "Model")

# Chargement du modèle et du scaler
model = pickle.load(open(os.path.join(MODEL_DIR, "model_svc_rbf.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb"))





# Liste des features attendues (dans le même ordre que df.drop(["Name", "TARGET_5Yrs"], axis=1))
FEATURES = [
    "GP",
    "MIN",
    "PTS",
    "FGM",
    "FGA",
    "FG%",
    "3P Made",
    "3PA",
    "3P%",
    "FTM",
    "FTA",
    "FT%",
    "OREB",
    "DREB",
    "REB",
    "AST",
    "STL",
    "BLK",
    "TOV"
]

app = Flask(__name__)

# 2. Endpoint de santé simple

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "message": "NBA model API is running"}), 200

# 3. Endpoint de prédiction

@app.route("/predict", methods=["POST"])
def predict():
    """
    Attend un JSON du type :
    {
        "GP": 75,
        "MIN": 28.5,
        "PTS": 12.3,
        ...
        "TOV": 1.7
    }
    """
    if not request.is_json:
        return jsonify({"error": "Le corps de la requête doit être au format JSON."}), 400

    data = request.get_json()

    # Vérifier que toutes les features attendues sont présentes
    missing = [feat for feat in FEATURES if feat not in data]
    if missing:
        return jsonify({
            "error": "Certaines features sont manquantes.",
            "missing_features": missing,
            "expected_features": FEATURES
        }), 400

    # Construire le vecteur de features dans le bon ordre
    try:
        values = []
        for feat in FEATURES:
            val = data[feat]
            # conversion en float (les entrées peuvent venir en string)
            values.append(float(val))

        features_array = np.array(values).reshape(1, -1)

    except ValueError:
        return jsonify({
            "error": "Toutes les features doivent être des valeurs numériques (convertibles en float)."
        }), 400

    # Normalisation avec le même scaler que pendant l'entraînement
    X_scaled = scaler.transform(features_array)

    # Prédiction
    pred = model.predict(X_scaled)[0]  # 0 ou 1



    response = {
        "prediction": int(pred),
        "meaning": "Player will last >= 5 years" if pred == 1 else "Player will NOT last 5 years",
    }



    return jsonify(response), 200

# 4. Lancement de l'app

if __name__ == "__main__":
        app.run(host="0.0.0.0", port=5001, debug=False, use_reloader=False)


