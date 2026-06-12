def init_team(team_stats, team):
    """
    Crée une entrée vide pour une équipe.
    """
    if team not in team_stats:
        team_stats[team] = {
            "matches": 0,
            "wins": 0,
            "goals_scored": 0,
            "goals_conceded": 0
        }


def build_team_stats(df):
    """
    Construit les statistiques de toutes les équipes.
    Retour :
        dictionnaire team_stats
    """

    team_stats = {}
    for _, row in df.iterrows():

        home = row["home_team"]
        away = row["away_team"]

        init_team(team_stats, home)
        init_team(team_stats, away)

        home_score = row["home_score"]
        away_score = row["away_score"]

        # Matchs joués
        team_stats[home]["matches"] += 1
        team_stats[away]["matches"] += 1

        # Buts marqués
        team_stats[home]["goals_scored"] += home_score
        team_stats[away]["goals_scored"] += away_score

        # Buts encaissés
        team_stats[home]["goals_conceded"] += away_score
        team_stats[away]["goals_conceded"] += home_score

        # Victoire
        if home_score > away_score:
            team_stats[home]["wins"] += 1
        elif away_score > home_score:
            team_stats[away]["wins"] += 1

    # Calcul des moyennes
    for team in team_stats:
        stats = team_stats[team]
        stats["winrate"] = (stats["wins"] /stats["matches"])
        stats["avg_goals"] = (stats["goals_scored"] /stats["matches"])
        stats["avg_conceded"] = (stats["goals_conceded"] /stats["matches"])

    return team_stats