from src.features import build_match_features


def predict_match(team1, team2, team_stats, model, scaler
):

    features = build_match_features(team1, team2, team_stats)
    features = scaler.transform(features)

    probabilities = model.predict_proba(features)[0]

    print("\n========================")
    print(f"{team1} VS {team2}")
    print("========================")

    print(
        f"{team2} gagne : "
        f"{probabilities[0]*100:.2f}%"
    )

    print(
        f"Nul : "
        f"{probabilities[1]*100:.2f}%"
    )

    print(
        f"{team1} gagne : "
        f"{probabilities[2]*100:.2f}%"
    )

    return probabilities