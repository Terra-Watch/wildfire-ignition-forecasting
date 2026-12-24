![TerraWatch. Where will the forest burn tomorrow? Forecast levels for 4 March 2025 with the fires a satellite then saw](docs/readme/banner.jpg)

**Will a satellite detect a fire in this patch of forest tomorrow?** We asked that for 7,148 forest cells in 17 Indian states, compared nine models on seven years of data, and turned the best one into the levels rangers see in the [TerraWatch app](https://github.com/Terra-Watch/dashboard).

[Dataset](https://zenodo.org/records/23804432) · [Run it](#run) · [Result tables](results/) · [Notebooks](notebooks/) · [Live site](https://terra-watch-tawny.vercel.app)

<table>
<tr>
<td width="25%" valign="top"><h3>81%</h3>of areas rated Extreme had a fire the next day (2025, never used in training)</td>
<td width="25%" valign="top"><h3>60% vs 48%</h3>where nothing was burning yet: our Extreme areas against a forecast from fire history alone</td>
<td width="25%" valign="top"><h3>0.519 vs 0.291</h3>average precision of XGBoost against past frequency; a random guess gets 0.02</td>
<td width="25%" valign="top"><h3>131 runs</h3>fixed by hash before the unseen states were scored, once</td>
</tr>
</table>

## A season, one day ahead

![Forecast levels on five days of 2025, with the forest cells where a satellite then saw a fire](docs/readme/five_days.png)

*Each day was forecast the day before. The season starts in the south in February and reaches central India and the Himalaya by April. These days were picked as examples for the app, so they are not a random sample.*

## Do the levels mean what they say?

Raw model scores are far too high to be read as chances, so the app never shows them. `scripts/13_forecast_levels.py` calibrates them on 2024, joins the cells into areas of about 55 km and cuts the chance at 10, 30 and 60%. In 2025:

| Level | Areas per day | Had a fire the next day |
|---|---|---|
| Extreme (60% or more) | 36 | 80.7% |
| High (30 to 60%) | 25 | 41.5% |
| Moderate (10 to 30%) | 36 | 17.2% |
| None (under 10%) | 556 | 0.7% |

Many areas burn day after day, so 81% sounds better than it is. The fair question is whether a simple rule that flags as many areas would do as well.

![The Extreme level against simple rules, for all areas and for areas with no fire yet](docs/readme/against_rules.png)

Over all areas the gain over the fire history alone is small and could be chance (3 points, interval -0.4 to 6.1). For areas with no fire yet it is 12 points (4 to 19). That is where the forecast earns its place.

## Nine models

![Average precision of nine models and three simple forecasts, in 2025 and in three unseen states](docs/readme/models.png)

Every trained model beats the simple forecasts, and the best ones cannot be told apart. XGBoost was chosen because it led on 2024. In 2025 it scored 0.519 (95% interval 0.417 to 0.572), level with the LSTM. In the states it had never seen, the graph network was ahead of it by 0.019.

The score is average precision, for which a random guess gets 0.02 here. Three things to know before quoting it:

- Most of the skill comes from recent fires. XGBoost with the fire history alone reaches 0.445. Taking the history away costs 0.119; taking the weather forecast away costs 0.016 (means over five training runs).
- Cells where nothing burned the day before are harder: 0.282, against 0.158 for past frequency.
- The filter that removes doubtful detections helps the score. On all detections it falls from 0.519 to 0.449.

![Average precision per state in 2025](docs/readme/by_state.png)

*The forecast is strongest in Tripura and Manipur (0.69) and weakest in Himachal Pradesh (0.19). Sikkim had only three fires in the test year and is left out.*

## The task, exactly

| | |
|---|---|
| Unit | One forest cell of 0.1 degrees (about 11 km) on one day |
| Question | Will VIIRS detect a fire inside the forest part of the cell on the next day? |
| Area | 7,148 cells in 17 states. Another 526 cells in Uttar Pradesh, West Bengal and Kerala were kept out of all training |
| Years | Trained on 2019 to 2023, all choices made on 2024, tested on 2025 |
| Inputs | 41 per cell and day: fire history, weather, the weather forecast for the target day, vegetation, land cover, terrain, people and roads |
| Rarity | 2.04% of the 2,574,304 cell-days of 2025 had a fire |

Forest means land inside mapped forest boundaries, whatever its tree cover. Heat that is probably not a forest fire, such as kilns, mines and power plants, is removed before the labels are made.

## How the pieces run

```mermaid
flowchart LR
  DS[("terrawatch-datasets")] --> TR["01 to 03<br/>simple forecasts, train, evaluate"]
  TR --> FZ["04 freeze<br/>131 runs fixed by hash"] --> BL["05 unseen states<br/>scored once"]
  TR --> LV["13 calibration,<br/>areas and levels"] --> BU["scripts/live<br/>signed model bundle"] --> DB["Daily job in<br/>the dashboard repository"]
```

## Run

The data comes from the sibling folder `../terrawatch-datasets/dataset/` (override with `WILDFIRE_DATA`). Download it from [Zenodo](https://zenodo.org/records/23804432).

```bash
make check                                           # compile every file, no data needed
make test                                            # unit tests, needs the dataset
python scripts/02_train_models.py cpu --out runs     # one stage; arguments are passed to the module
```

The blind states are scored once, after `04_freeze_protocol.py`:

```bash
WILDFIRE_FINAL=1 python scripts/05_score_blind_states.py
```

Exact package versions that produced the results: [`requirements.lock`](requirements.lock).

<details>
<summary><b>Layout of the repository</b></summary>

| Path | Content |
|---|---|
| `src/wildfire_forecast/` | The library: `data` (loaders), `metrics`, `harness` (train and score one model), `neural_nets`, `reference_models`, `train` (job queues), `evaluate`, `freeze`, `score_blind`, `confidence_intervals`, `paired_tests`, `permutation_importance`, `landcover_split`, `risk_map`, `rescore_check` |
| `scripts/` | Numbered stages `01` to `19`, each a thin launcher for the module of the same name; `train_one_model.py` is called by the queues |
| `scripts/cloud/` | Shell jobs for the cloud machines (training, evaluation, blind scoring, extras) |
| `scripts/live/` | Building the live bundle and stores for the dashboard (see its README) |
| `notebooks/` | Nine notebooks that explain the data, `00` to `08`: detections, forest cells, weather, land cover, terrain, labels, the model input, the GFS forecast |
| `results/` | The final study tables, `freeze.json`, `blind/`, `extras/`, `run_manifests/` (the manifest of every run), `forecast_levels.json` |
| `docs/readme/` | The figures of this page and the script that draws them |
| `tests/` | Unit tests |
| `runs/`, `runs_local/`, `live_state*/`, `bundle_inputs/` | Run outputs and live state (not tracked) |

</details>

## Limits

- The label is a satellite detection. Small fires and fires under cloud are missed, so a low chance does not prove that there is no fire.
- The forecast was weak in Himachal Pradesh and Uttarakhand in 2025, and Sikkim had too few fires to judge. The app marks these states.
- The study inputs come from archives. The daily job uses Open-Meteo in place of ERA5-Land and a seasonal average for vegetation. The vegetation average cost 0.0017 on 2025; the effect of the live weather has not been measured from end to end.
- The levels were checked on 2025 after the study had been frozen. `forecast_levels.json` says so in its field `report`.

## Cite

Citation data is in [`CITATION.cff`](CITATION.cff). Code is MIT licensed; the dataset is CC BY 4.0.
