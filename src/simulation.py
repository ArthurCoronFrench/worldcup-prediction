import numpy as np

from src.features import build_match_features


def simulate_match(team1, team2, team_stats, model, scaler, n_simulations=10000):

    features = build_match_features(team1, team2, team_stats)
    features = scaler.transform( features)
    probabilities = model.predict_proba(features)[0]

    classes = model.classes_
    counts = {c: 0 for c in classes}

    for _ in range(n_simulations):
        result = np.random.choice(classes,p=probabilities)
        counts[result] += 1

    for key in counts:
        counts[key] = (counts[key]/ n_simulations) * 100

    return counts