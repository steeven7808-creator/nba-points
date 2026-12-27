# NBA Player Points Forecasting

Predicts how many points an NBA player will score in his next game, using only information available before tip-off. The focus is a careful evaluation: no data leakage, strong baselines and fair comparisons.

**Live demo:** https://nba-points-replay.onrender.com (free hosting, so the first load can take about a minute)

**Main finding:** a PyTorch LSTM and plain linear regression tie (test MAE 4.630 vs 4.631 points) when both get the same inputs. Both beat the best simple baseline, a 10-game average, by 1.8%.

![Test MAE by model](results/test_mae.png)

## Reproduce

Python 3.11:

    pip install -r requirements.txt
    bash run_all.sh

The first run downloads the data from stats.nba.com. Seeds are fixed, and all tables and charts are saved in `results/`.

## Data and split

131,292 regular-season player-game rows from `nba_api`, seasons 2021-22 to 2025-26.

| Split | Seasons | Rows used |
|---|---|---|
| Train | 2021-22 to 2023-24 | 62,530 |
| Validation | 2024-25 | 20,932 |
| Test | 2025-26 | 21,204 |

A row is used once the player has 10 earlier games in the same season. The split is by season, never random. The evaluation setup was committed before the test season was scored.

## Preventing leakage

- Rolling features are shifted, so the current game is never included. Opponent features follow the same rule.
- Scaling uses training statistics only.
- A test overwrites every game from a cutoff date onward and checks that features up to that date do not change.

## Models

- **Baselines:** last game, 10-game average, season average.
- **Linear regression and LSTM:** both see points, minutes, field goal attempts and free throw attempts for each of the last 10 games, plus season average, home/away, rest days, and the opponent's recent points allowed and win rate.
- **LSTM training:** hidden size 32, Adam (learning rate 1e-3), batch size 256, MSE loss, early stopping on validation (patience 5), 3 seeds.

## Results on the test season

| Model | MAE | RMSE |
|---|---|---|
| Last game | 6.066 | 8.032 |
| Season average | 4.740 | 6.215 |
| 10-game average | 4.716 | 6.181 |
| Linear regression | 4.631 | 6.009 |
| LSTM (mean of 3 seeds) | 4.630 ± 0.003 | 6.004 |

MAE by the player's average minutes over the previous 10 games:

| Recent minutes | Games | Avg points | 10-game average | Linear regression | LSTM |
|---|---|---|---|---|---|
| Under 15 | 4,112 | 4.4 | 3.345 | 3.324 | 3.335 |
| 15 to 25 | 7,470 | 8.4 | 4.414 | 4.352 | 4.345 |
| 25+ | 9,622 | 16.0 | 5.537 | 5.405 | 5.404 |

## Ablations on the validation season

| Variant | Linear MAE | LSTM MAE |
|---|---|---|
| Full, last 10 games | 4.683 | 4.683 ± 0.004 |
| Last 5 games only | 4.685 | 4.687 ± 0.008 |
| No opponent or rest | 4.690 | 4.694 ± 0.007 |
| Shuffled game order | 4.725 | 4.740 ± 0.006 |

![Ablation results](results/ablation.png)

- Game order carries signal: recent games are more informative than older ones.
- Opponent and rest features help only slightly, and 5 games do about as well as 10.
- An earlier comparison favored the LSTM only because linear regression was given averages instead of the full game sequence. With equal inputs, the gap disappeared.

## Limitations

- Only players who actually played are included, so the model does not predict whether someone will play.
- The first 10 games of each player's season are not predicted.
- Injury reports, starting lineups and absent teammates are not used. Rest days only partly reflect injuries.
- Some neutral-site games in 2022-23 and 2023-24 are labeled as home games in the source data.
- There was no large hyperparameter search, so a tuned or larger network might do better.

## Replay app

A small FastAPI app that replays the test season day by day, showing predictions next to actual points:

    python -m uvicorn app:app

Then open http://127.0.0.1:8000. The live demo runs the same app with the smaller `requirements-app.txt`. It reads saved predictions and does not run the models.
