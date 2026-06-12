from src.data_loader import load_matches
from src.team_stats import build_team_stats
from src.features import get_result, build_ml_dataset
from src.model import train_model
from src.prediction import predict_match
from src.simulation import simulate_match


# CHARGEMENT
df = load_matches()

print("Nombre de matchs :",len(df)
)

# VARIABLE CIBLE
df["result"] = df.apply(get_result, axis=1)

# STATS EQUIPES
team_stats = build_team_stats(df)

print("\nFrance")
print(team_stats["France"])

# DATASET ML
ml_df = build_ml_dataset(
    df,
    team_stats
)

# ENTRAINEMENT
model, scaler = train_model(
    ml_df
)

# PREDICTION
predict_match(
    "France",
    "Brazil",
    team_stats,
    model,
    scaler
)

# SIMULATION
results = simulate_match(
    "France",
    "Brazil",
    team_stats,
    model,
    scaler
)

print("\n=== SIMULATION ===")
print(results)