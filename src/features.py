import pandas as pd


def get_result(row):
    """
    Transforme un score en classe:
    1  = victoire domicile
    0  = nul
    -1 = victoire extérieur
    """
    if row["home_score"] > row["away_score"]:
        return 1
    elif row["home_score"] < row["away_score"]:
        return -1
    return 0


def build_ml_dataset(df, team_stats):
    rows = []
    for _, match in df.iterrows():
        home = match["home_team"]
        away = match["away_team"]
        home_stats = team_stats[home]
        away_stats = team_stats[away]
        rows.append({
            "winrate_diff":home_stats["winrate"]- away_stats["winrate"],
            "goals_diff":home_stats["avg_goals"]- away_stats["avg_goals"],
            "defense_diff":away_stats["avg_conceded"]- home_stats["avg_conceded"],
            "neutral":match["neutral"],
            "result":match["result"]
        })

    return pd.DataFrame(rows)


def build_match_features(team1, team2, team_stats, neutral=1):
    """
    Crée les features pour un match futur.
    """
    stats1 = team_stats[team1]
    stats2 = team_stats[team2]
    return pd.DataFrame([{
        "winrate_diff":stats1["winrate"] - stats2["winrate"],
        "goals_diff":stats1["avg_goals"] - stats2["avg_goals"],
        "defense_diff":stats2["avg_conceded"] - stats1["avg_conceded"],
        "neutral":neutral
    }])