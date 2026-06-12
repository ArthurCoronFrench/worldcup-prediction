import pandas as pd


def load_matches(path="data/results.csv"):
    """
    Charge le dataset et applique un premier nettoyage.
    Retourne :
        DataFrame prêt à être utilisé.
    """

    df = pd.read_csv(path)
    # Conversion de la date
    df["date"] = pd.to_datetime(df["date"])
    # True/False -> 1/0
    df["neutral"] = df["neutral"].astype(int)
    # On garde uniquement les match après 2000
    df = df[df["date"] >= "2000-01-01"].copy()
    # Suppression des matchs futurs sans score
    df = df.dropna(subset=["home_score", "away_score"])
    return df