# results/P3_Final

Produced by `python model/p3/finalize.py --run-tests` from the saved outputs of every round. Validation only.

| File | Content |
|---|---|
| `all_models_validation.csv` | every model of L1 .. L2-D on Validation A and B, with the round, setting and evidence level |
| `raw_vs_processed_all.csv` | every strict raw-vs-processed pair: difference and 95% CI on B (overall, tail), difference on A |
| `hypotheses_summary.csv` | hypothesis, criterion, result and verdict of each round |
| `cost_summary.csv`, `cost_definitions.json` | feature preprocessing / model build / training / online inference per model, with definitions |
| `final_candidates.json` | the candidate models (NOT locked), their settings and where each setting was frozen |
| `ranking_export_check.json` | full validation rankings of the 11 candidates were exported, verified and deleted; hashes are recorded |
| `audit.json` | saved outputs vs manifests, frozen configs vs SHA256, git state, unit-test outcome |
| `final_pipeline.svg` | offline / online pipeline of the candidate models |
| `figures/fig1..fig5` | overall comparison, overall vs tail, raw vs processed, cost, feature-enhanced EASE trade-off (fig5 is written by `P3_Final.ipynb`) |

Validation A was used to choose settings; Validation B was looked at in every round. Nothing here is test evidence.
