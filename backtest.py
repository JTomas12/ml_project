"""Portfolio benchmark. At prediction time only prior team results are available."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["win_rate", "margin", "scored", "rebounds", "assists", "turnovers"]


def lagged(teams):
    if teams.duplicated(["year", "tmID"]).any() or (teams.GP <= 0).any():
        raise ValueError("Expected one row per team-season and positive games played.")
    if not teams.playoff.isin(["Y", "N"]).all():
        raise ValueError("Backtests require observed outcomes.")
    stats = pd.DataFrame({
        "year": teams.year + 1, "tmID": teams.tmID,
        "win_rate": teams.won / teams.GP,
        "margin": (teams.o_pts - teams.d_pts) / teams.GP,
        "scored": teams.o_pts / teams.GP, "rebounds": teams.o_reb / teams.GP,
        "assists": teams.o_asts / teams.GP, "turnovers": teams.o_to / teams.GP,
    })
    return teams[["year", "tmID", "confID", "playoff"]].merge(
        stats, how="left", on=["year", "tmID"], validate="one_to_one")


def picks(frame, scores):
    ranked = frame.assign(score=np.asarray(scores)).sort_values(
        ["confID", "score", "tmID"], ascending=[True, False, True])
    return ranked.groupby("confID").head(4)


def evaluate(teams):
    data = lagged(teams)
    results = []
    for year in range(3, 11):
        train = data.loc[(data.year >= 2) & (data.year < year)]
        test = data.loc[data.year == year]
        if test.groupby("confID").playoff.apply(lambda col: col.eq("Y").sum()).to_dict() != {"EA": 4, "WE": 4}:
            raise ValueError(f"Unexpected qualifying format in season {year}")
        fill = train[FEATURES].median()
        x = train[FEATURES].fillna(fill)
        z = test[FEATURES].fillna(fill)
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(x, train.playoff.eq("Y"))
        row = {"season": year}
        for name, scores in [("wins", z.win_rate), ("logistic", model.predict_proba(z)[:, 1])]:
            row[name] = int(picks(test, scores).playoff.eq("Y").sum())
        results.append(row)
    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teams", type=Path, help="Path to historical teams.csv")
    result = evaluate(pd.read_csv(parser.parse_args().teams))
    print(result.to_string(index=False))
    print("Correct qualifiers out of 64:", result[["wins", "logistic"]].sum().to_dict())
