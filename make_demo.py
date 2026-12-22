"""Generate fictional seasons for exercising both pipelines, without course files."""
from pathlib import Path
import numpy as np
import pandas as pd
from predict import STATS, COLS


def generate(root):
    rng = np.random.default_rng(42)
    strength = rng.normal(size=12)
    people, past, history, future, roster = {}, [], [], [], []
    for year in range(1, 12):
        strength = .7 * strength + rng.normal(size=12)
        for t, value in enumerate(strength):
            conf = "EA" if t < 6 else "WE"
            team = f"{conf}{t % 6 + 1}"
            info = dict(year=year, tmID=team, confID=conf)
            total = np.zeros(len(COLS), dtype=int)
            for i in range(8):
                pid = f"P{t:02d}-{i}-{year if i == 7 else 0}"
                people[pid] = ["G", "F", "C"][i % 3]
                row = dict(year=year, tmID=team, playerID=pid)
                if year == 11:
                    roster.append(row)
                    continue
                pace = np.clip(1 + .1 * value + rng.normal(0, .12), .45, 1.65)
                stats = rng.poisson(np.array([300,35,75,60,25,11,45,250,109,70,55,80,27,51])*pace)
                total += stats
                history.append({**row, **dict(zip(STATS, stats))})
            if year == 11:
                future.append(info)
            else:
                wins = int(np.clip(17 + 4 * value + rng.normal(0, 3), 0, 34))
                past.append({**info, **dict(zip(COLS, total)), "GP":34, "won":wins,
                             "d_pts":int(rng.normal(2400, 100)), "o_reb":total[1]+total[2]})
    teams = pd.DataFrame(past)
    rank = teams.groupby(["year", "confID"]).won.rank(method="first", ascending=False)
    teams["playoff"] = np.where(rank <= 4, "Y", "N")
    for folder, name, data in [
        ("dataset","teams",teams), ("dataset","players_teams",history),
        ("dataset","players",list(dict(bioID=k, pos=v) for k,v in people.items())),
        ("kaggle_dataset","teams",future), ("kaggle_dataset","players_teams",roster)]:
        path = root / folder / f"{name}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(data).to_csv(path, index=False)


if __name__ == "__main__":
    generate(Path("demo"))
