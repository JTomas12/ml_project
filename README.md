# AC Project · WNBA playoff prediction

**FEUP · Machine Learning**  
João Teixeira, Daniel Bernardo and Luís Tavares

Can we predict which teams will make the playoffs before the first game? This project approaches that question from two angles. The original team project forecasts player performance for the incoming roster. A separate historical benchmark asks how much we can learn from last season’s team statistics alone.

## What did last season tell us?

In eight historical seasons, logistic regression identified **44 of 64 qualifiers (68.8%)**. Ranking teams by their previous win rate identified **41 (64.1%)**. The model found three more qualifiers across eight seasons. It won three comparisons, tied four and lost one.

![Number of correct selections for seasons 3–10. Win rate 5, 3, 5, 6, 6, 5, 6, 5. Logistic regression 5, 5, 6, 6, 6, 6, 5, 5.](docs/benchmark.svg)

These are results from the portfolio [team benchmark](backtest.py). They do not measure the player ensemble. The dataset has no observed Season 11 playoff labels, so the ensemble produces a forecast only.

### How the benchmark works

For each season from 3 to 10, train on earlier seasons starting with Season 2. A team’s inputs come from the immediately preceding year. They include win rate, point differential per game, points, rebounds, assists and turnovers per game. Missing history for a team ID is filled with training-set medians. Scaling also uses training data only.

Each method selects four teams per conference, matching the historical dataset. A correct pick is a selected team that actually qualified. Ties are broken by team ID. The chart counts qualifying teams, so correctly excluding a non-qualifier never increases the score. Eight seasons offer limited evidence about how well this approach would generalize.

## From rosters to rankings

1. **Project returning players.** Combine multiple stints within a season, then fit a weighted linear trend for each player’s 14 box-score statistics. A season two years ago receives half the weight of last season. Negative projections fall back to the last observed value.
2. **Estimate rookies.** Use historical first-season averages by position. Exclude the first observed year when identifying rookies because earlier careers are unknown. Use a pooled average for unfamiliar positions.
3. **Build team features.** Sum projected contributions across each Season 11 roster. Split projections equally across teams when a player appears on multiple rosters. This is a simplifying assumption because future playing time is unknown.
4. **Rank teams.** Fit k-nearest neighbors, random forest, an RBF support vector machine and a multilayer perceptron on observed team totals from seasons 2–10. Average their positive-class scores and take four teams per conference.

The scores are ranking signals. Training uses observed team totals while the forecast uses estimated totals. That difference and uncertain roster minutes can affect the rankings. The next evaluation would require historical preseason rosters to test the full player pipeline without using knowledge of later trades.

## Run the demo

Use Python 3.12. Run these commands from the repository root in Windows PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe make_demo.py
.\.venv\Scripts\python.exe predict.py
.\.venv\Scripts\python.exe backtest.py demo/dataset/teams.csv
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

On macOS or Linux use `python3.12 -m venv .venv` and replace the Windows Python path with `.venv/bin/python`.

The demo generates fictional records locally. Expect **12 teams, 8 selections and 4 qualifiers in each conference**. Inspect the individual model scores in `outputs/demo_scores.csv` and the binary decisions in `outputs/demo_prediction.csv`. The demo checks the mechanics. It produces different results from the historical chart.

## Reproduce the historical analysis

The original 142 team-season rows and 1,876 player-stint rows are excluded. With authorized local files, follow the [input guide](docs/data.md). The benchmark needs only the historical teams file.

```bash
python backtest.py dataset/teams.csv
python docs/chart.py dataset/teams.csv
python predict.py --data .
```

Use the environment’s Python interpreter. The chart script writes a new benchmark.svg in the working directory. Running the forecast also requires player records and Season 11 rosters.

## Original work and portfolio changes

The team’s notebooks cover [exploration](notebooks/data_analysis.ipynb), [model experiments](notebooks/notebook.ipynb) and [competition submission](notebooks/notebook_kaggle_submission.ipynb). Outputs and local metadata have been cleared. The notebooks are historical references and require the complete course data. Ignore metrics computed against placeholder Season 11 labels.

The portfolio edition adds [a revised forecast](predict.py), [synthetic data generation](make_demo.py), [tests](tests/test_pipeline.py) and the separate historical benchmark. The revised implementation uses training-only scaling, fixed random seeds, explicit handling of multi-team players and a simple mean of model scores. Its rankings may differ from the original submission.
