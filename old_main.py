from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix

import pandas as pd
import numpy as np


# ============================================================
# CHARGEMENT ET NETTOYAGE
# ============================================================

df = pd.read_csv("data/results.csv")

df["date"] = pd.to_datetime(df["date"])
df["neutral"] = df["neutral"].astype(int)

df = df[df["date"] >= "2000-01-01"].copy()      # suppression avant année 2000

df = df.dropna(                                 # Enlevage des NaNs qui sont les matchs de 2026
    subset=["home_score", "away_score"]
)

print("Nombre de matchs :", len(df))


# ============================================================
# RESULTAT DU MATCH
# ============================================================

def get_result(row):                                    # Trasnforme les résultats en plus simple, 1 si victoire, -1 si défaite, 0 si nul
    if row["home_score"] > row["away_score"]:
        return 1
    elif row["home_score"] < row["away_score"]:
        return -1
    return 0


df["result"] = df.apply(
    get_result,
    axis=1
)


# ============================================================
# STATISTIQUES DES EQUIPES
# ============================================================

team_stats = {}         


def init_team(team):                            # crée un dictionnaire de statistiques pour chaque pays

    if team not in team_stats:

        team_stats[team] = {
            "matches": 0,
            "wins": 0,
            "goals_scored": 0,
            "goals_conceded": 0
        }


for _, row in df.iterrows():

    home = row["home_team"]
    away = row["away_team"]

    init_team(home)
    init_team(away)

    home_score = row["home_score"]
    away_score = row["away_score"]

    team_stats[home]["matches"] += 1
    team_stats[away]["matches"] += 1

    team_stats[home]["goals_scored"] += home_score
    team_stats[away]["goals_scored"] += away_score

    team_stats[home]["goals_conceded"] += away_score
    team_stats[away]["goals_conceded"] += home_score

    if home_score > away_score:
        team_stats[home]["wins"] += 1

    elif away_score > home_score:
        team_stats[away]["wins"] += 1


# ============================================================
# MOYENNES
# ============================================================

for team in team_stats:

    stats = team_stats[team]

    stats["winrate"] = (
        stats["wins"] /
        stats["matches"]
    )

    stats["avg_goals"] = (
        stats["goals_scored"] /
        stats["matches"]
    )

    stats["avg_conceded"] = (
        stats["goals_conceded"] /
        stats["matches"]
    )


print(team_stats["France"])

print("\n=== TOP 20 PAR WINRATE ===\n")

ranking = sorted(
    team_stats.items(),
    key=lambda x: x[1]["winrate"],
    reverse=True
)

for team, stats in ranking[:20]:

    print(
        f"{team:20}"
        f" WR={stats['winrate']:.3f}"
        f" GF={stats['avg_goals']:.2f}"
        f" GA={stats['avg_conceded']:.2f}"
        f" Matches={stats['matches']}"
    )
# ============================================================
# CREATION DU DATASET MACHINE LEARNING
# ============================================================

rows = []

for _, match in df.iterrows():

    home = match["home_team"]
    away = match["away_team"]

    home_stats = team_stats[home]
    away_stats = team_stats[away]

    rows.append({

        "winrate_diff":
            home_stats["winrate"] -
            away_stats["winrate"],

        "goals_diff":
            home_stats["avg_goals"] -
            away_stats["avg_goals"],

        "defense_diff":
            away_stats["avg_conceded"] -
            home_stats["avg_conceded"],

        "neutral":
            match["neutral"],

        "result":
            match["result"]
    })


ml_df = pd.DataFrame(rows)

print(ml_df.head())


# ============================================================
# X / y
# ============================================================

X = ml_df.drop(columns=["result"])
y = ml_df["result"]


# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ============================================================
# NORMALISATION
# ============================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# ============================================================
# ENTRAINEMENT
# ============================================================

model = LogisticRegression(
    max_iter=1000
)

model.fit(
    X_train,
    y_train
)

print("\n=== IMPORTANCE DES VARIABLES ===\n")

for feature, coef in zip(
    X.columns,
    np.mean(np.abs(model.coef_), axis=0)
):

    print(f"{feature:20} {coef:.4f}")
# ============================================================
# EVALUATION
# ============================================================

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

print()
print("Accuracy :", accuracy)
print("Classes :", model.classes_)
print()


cm = confusion_matrix(
    y_test,
    predictions
)

print("\n=== MATRICE DE CONFUSION ===\n")
print(cm)

# ============================================================
# FONCTION DE CREATION DE FEATURES
# ============================================================

def build_match_features(team1, team2, neutral=1):

    stats1 = team_stats[team1]
    stats2 = team_stats[team2]

    return pd.DataFrame([{

        "winrate_diff":
            stats1["winrate"] -
            stats2["winrate"],

        "goals_diff":
            stats1["avg_goals"] -
            stats2["avg_goals"],

        "defense_diff":
            stats2["avg_conceded"] -
            stats1["avg_conceded"],

        "neutral":
            neutral
    }])

def compare_teams(team1, team2):

    features = build_match_features(
        team1,
        team2
    )

    features = scaler.transform(
        features
    )

    proba = model.predict_proba(
        features
    )[0]

    print("\n====================")
    print(f"{team1} VS {team2}")
    print("====================")

    print(
        f"{team2} gagne : {proba[0]*100:.2f}%"
    )

    print(
        f"Nul           : {proba[1]*100:.2f}%"
    )

    print(
        f"{team1} gagne : {proba[2]*100:.2f}%"
    )
# ============================================================
# PREDICTION D'UN MATCH
# ============================================================

team1 = "France"
team2 = "Brazil"

match_features = build_match_features(team1, team2, neutral=1)
match_features = scaler.transform(match_features)
proba = model.predict_proba(match_features)[0]
print("Probabilités :")
print("\n=== FRANCE VS BRAZIL ===\n")
print(f"{team2} gagne : {proba[0]*100:.2f}%")
print(f"Match nu : {proba[1]*100:.2f}%")
print(f"{team1} gagne : {proba[2]*100:.2f}%")
print()

compare_teams("France", "Brazil")
compare_teams("France", "Argentina")
compare_teams("Spain", "Germany")
# ============================================================
# SIMULATION MONTE CARLO
# ============================================================

def simulate_match(team1, team2, n_simulations=10000):

    match_features = build_match_features(
        team1,
        team2,
        neutral=1
    )

    match_features = scaler.transform(
        match_features
    )

    probabilities = model.predict_proba(
        match_features
    )[0]

    classes = model.classes_

    counts = {
        c: 0
        for c in classes
    }

    for _ in range(n_simulations):

        result = np.random.choice(
            classes,
            p=probabilities
        )

        counts[result] += 1

    for key in counts:

        counts[key] = (
            counts[key] /
            n_simulations
        ) * 100

    return counts


# ============================================================
# TEST
# ============================================================

results = simulate_match(
    "France",
    "Brazil",
    n_simulations=10000
)

print()
print("Simulation France vs Brazil")
print(results)