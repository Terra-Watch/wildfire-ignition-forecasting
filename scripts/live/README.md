# Building the live bundle

The daily forecast runs in GitHub Actions in the [dashboard repository](https://github.com/Terra-Watch/dashboard) (`.github/workflows/daily-forecast.yml`, code in `forecast/live/`). This folder holds what is run once per model release to prepare it:

| Script | What it does |
|---|---|
| `make_bundle.py` | Builds and signs the model bundle, with its golden test, from the finished study runs |
| `init_detection_store.py` | Builds the store of detections with their quality scores |
| `init_fire_store.py` | Builds the fire-history store from the dataset |

How the bundle and the stores reach the job, and how a day is scored: `forecast/README.md` in the dashboard repository.

Tests: `RISK_TEST_BUNDLE=BUNDLE python -m unittest tests.test_bundle tests.test_live_fire` from the repository root (bundle golden test, fire-history parity).

Each run flags known gaps in its field `degraded`: vegetation is a seasonal average, and if the GFS forecast is missing its inputs are set to zero.
