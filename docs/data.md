# Local data guide

Run from the repository root. Keep course data outside Git. Pass a parent folder to `predict.py --data` with the following structure.

| File | Required fields |
|---|---|
| dataset/teams.csv | year, tmID, confID, playoff and the 14 offensive fields in predict.py. The benchmark additionally needs GP, won, d_pts and o_reb. |
| dataset/players.csv | bioID, pos |
| dataset/players_teams.csv | playerID, tmID, year and the 14 player fields below |
| kaggle_dataset/teams.csv | year, tmID, confID |
| kaggle_dataset/players_teams.csv | year, tmID, playerID |

Use seasons 1–10 for historical data and 11 for target rosters. Conference codes are EA and WE. Historical playoff labels are Y and N. Team IDs and player IDs must match across files.

| Player | Team | Player | Team |
|---|---|---|---|
| points | o_pts | oRebounds | o_oreb |
| dRebounds | o_dreb | assists | o_asts |
| steals | o_stl | blocks | o_blk |
| turnovers | o_to | fgAttempted | o_fga |
| fgMade | o_fgm | ftAttempted | o_fta |
| ftMade | o_ftm | threeAttempted | o_3pa |
| threeMade | o_3pm | PF | o_pf |

The backtest alone uses year, tmID, confID, playoff, GP, won, o_pts, d_pts, o_reb, o_asts and o_to. It expects two conferences and four qualifiers per conference in every evaluated season.

The notebooks also read auxiliary tables such as coaches, awards and postseason records. Use a disposable working directory with copies of the original inputs and install requirements-notebooks.txt. Some cells write CSVs. The synthetic demo supports the Python scripts only.
