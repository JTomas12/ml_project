"""Portfolio adaptation of the team's Season 11 player projection and team ranking."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from backtest import picks

STATS = dict(points="o_pts", oRebounds="o_oreb", dRebounds="o_dreb",
             assists="o_asts", steals="o_stl", blocks="o_blk", turnovers="o_to",
             fgAttempted="o_fga", fgMade="o_fgm", ftAttempted="o_fta",
             ftMade="o_ftm", threeAttempted="o_3pa", threeMade="o_3pm", PF="o_pf")
COLS = list(STATS.values())


def project(history, players, roster, year=11):
    """Combine prior stints. Split a multi-team projection equally across listed teams."""
    data = history.loc[history.year < year].groupby(
        ["playerID", "year"], as_index=False)[list(STATS)].sum()
    positions = players.set_index("bioID").pos
    first = data.drop_duplicates("playerID")
    rookies = first[first.year > data.year.min()].copy()
    rookies["position"] = rookies.playerID.map(positions)
    means = rookies.groupby("position")[list(STATS)].mean()
    fallback = (rookies if len(rookies) else data)[list(STATS)].mean()
    records = {key: block for key, block in data.groupby("playerID")}
    rows = []
    for player, group in roster.groupby("playerID"):
        if player in records:
            past = records[player]
            stats = past[list(STATS)].to_numpy()
            trend = LinearRegression().fit(past[["year"]].to_numpy(), stats,
                                           sample_weight=1 / (year - past.year))
            forecast = trend.predict([[year]])[0]
            forecast = np.where(forecast < 0, stats[-1], forecast)
        else:
            pos = positions.get(player)
            forecast = (means.loc[pos] if pos in means.index else fallback).to_numpy()
        teams = group.tmID.unique()
        for team in teams:
            rows.append([team, *(forecast / len(teams))])
    return pd.DataFrame(rows, columns=["tmID", *COLS]).groupby("tmID").sum()


def predict(teams, future, history, players, roster):
    train = teams[teams.year.between(2, 10)]
    target = future.loc[future.year == 11, ["tmID", "confID"]].copy()
    projections = project(history, players, roster[roster.year == 11])
    if (target.tmID.duplicated().any() or set(target.tmID) != set(projections.index)
            or set(target.confID) != {"EA", "WE"} or target.confID.value_counts().min() < 4):
        raise ValueError("Check Season 11 team IDs, conferences and roster coverage.")
    models = {
        "knn": KNeighborsClassifier(n_neighbors=10),
        "forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "svm": SVC(C=10, probability=True, random_state=42),
        "mlp": MLPClassifier(hidden_layer_sizes=(50, 25), activation="logistic",
                             max_iter=2000, random_state=42),
    }
    for name, estimator in models.items():
        model = make_pipeline(StandardScaler(), estimator)
        model.fit(train[COLS], train.playoff.eq("Y"))
        target[name] = model.predict_proba(projections.loc[target.tmID, COLS])[:, 1]
    target["score"] = target[list(models)].mean(axis=1)
    selected = picks(target, target.score)
    target["Playoff"] = target.tmID.isin(selected.tmID).astype(int)
    return target.sort_values(["confID", "score", "tmID"], ascending=[True, False, True])


def load(root):
    return [pd.read_csv(root / f"{folder}/{name}.csv") for folder, name in [
        ("dataset", "teams"), ("kaggle_dataset", "teams"), ("dataset", "players_teams"),
        ("dataset", "players"), ("kaggle_dataset", "players_teams")]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("demo"))
    args = parser.parse_args()
    result = predict(*load(args.data))
    print(result.round(3).to_string(index=False))
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    label = "demo" if args.data == Path("demo") else "local"
    result.to_csv(out / f"{label}_scores.csv", index=False)
    result[["tmID", "Playoff"]].sort_values("tmID").to_csv(
        out / f"{label}_prediction.csv", index=False)
