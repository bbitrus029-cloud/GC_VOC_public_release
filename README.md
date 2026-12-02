# Gastric-lesion VOC study

This repository contains scientific code, processed sensor data, frozen predictions, fitted models and
method records for a study of exhaled volatile organic compounds (VOCs) and gastric-lesion risk stratification.

The endpoint is **high-grade gastric lesion**: HGIN, EGC and AGC are positive; HC, BGL and LGIN are negative.
Model scores are not gastric-cancer probabilities. Validation uses an internal random holdout from the same
center, device and period. The enriched case-control/two-gate sampling and breath collection after diagnostic
endoscopy and indicated biopsy, but before treatment, limit interpretation. Population screening, validated
pre-endoscopy triage, clinical benefit, deployment readiness, and prospective or external validation have not
been established. LGIN findings are exploratory because biopsy can undergrade disease and reference standards
differ. Cross-responsive MOS channels support sensor-response-pattern evidence; they do not identify individual
molecules or establish disease-specific VOCs or causal effects.

## Scientific questions

| Question | Code and inputs | Numerical results | What can a reader reproduce? |
| --- | --- | --- | --- |
| How did preprocessing and QC shape the cohort and signals? | [QC and preprocessing](src/data/preprocessing.py), [stage calculations](src/analysis/efigure4_preprocessing_stage_aggregate_replay.py), [processing rules](configs/preprocessing.yaml) | [Cohort flow](outputs/analysis/posthoc_final_cohort_flow.csv), [quartiles by processing stage](outputs/analysis/efigure4_preprocessing_stage_aggregate_replay/stage_channel_frame_summary.csv) | Inspect stage summaries and exclusions. Replaying acquisition through QC requires withheld raw recordings. |
| How was the model developed and selected? | [Training](src/training/), [selection rule](src/analysis/model_selection.py), [processed features](data/processed/features/pipeline_b_raw.csv), [locked folds](data/processed/splits/) | [Nested-CV predictions](outputs/predictions/), [MiniRocket CV summary](outputs/metrics/binary_minirocket_ridge_nested_cv_summary.csv), [selection record](docs/modeling/validated_modeling_run_summary.md) | Inspect out-of-fold (OOF) scores and compare frozen CV estimates across models. The fitted models support final-model inference. |
| How well did the selected model perform on internal testing? | [Inference check](scripts/verify_release_models.py), [metric definitions](src/evaluation/metrics.py), [fitted models](MODEL_INDEX.json), [locked split](data/processed/splits/train_test_split.npz) | [Test predictions](outputs/predictions/binary_minirocket_ridge_test_predictions.csv), [test estimates and intervals](outputs/metrics/binary_minirocket_ridge_test_metrics.csv), [six-model binned calibration](outputs/analysis/efigure10_six_model_binned_calibration/calibration_points.csv) | Run fitted MiniRocket inference. Independently recalculate eight point estimates from the stored scores using the [primary metric check](scripts/verify_primary_metrics.py). |
| How do modeled endoscopy yield and net benefit vary with prevalence? | [Fixed-threshold yield](src/analysis/clinical_translation.py), [decision-curve analysis](src/analysis/dca.py) | [Yield scenarios](outputs/analysis/two_tier_risk_stratification_minirocket_ridge.csv), [net benefit by threshold](outputs/analysis/dca_minirocket_ridge.csv) | Compare procedures per case at the frozen operating threshold. Inspect net benefit for `model`, `treat_all` and `treat_none` across 98 thresholds from 0.01 to 0.98. |
| How do sensor responses vary by endpoint and clinical category? | [Grouped quantiles](src/analysis/grouped_sensor_responses.py), [processed signals](data/processed/sequences/pipeline_a_raw.npz), [retained index](data/processed/sample_index.csv) | [Group, channel and frame quartiles](outputs/analysis/grouped_sensor_responses/group_channel_frame_summary.csv) | Recalculate every cell from the 972 participants and compare the serialized table byte for byte. |
| Which sensor channels contributed to discrimination? | [Channel-block permutation](src/analysis/figure3_unified_channel_block_permutation.py), [processed inputs](data/processed/), [fitted models](MODEL_INDEX.json) | [Per-model AUROC changes](outputs/analysis/figure3_unified_channel_block_permutation/channel_importance_summary.csv), [cross-model summary](outputs/analysis/figure3_unified_channel_block_permutation/channel_consensus_summary.csv) | Inspect the stored permutation results and [explanations](outputs/shap/). The historical permutation entry point requires original input order and execution records. |
| How did disease spectrum, clinical covariates and biomarkers affect the comparisons? | [Subgroups](src/analysis/subgroup_analysis.py), [marker model](src/analysis/tumor_marker_model.py), [fusion](src/analysis/vocs_marker_fusion.py), [CA19-9 parsing correction](src/analysis/etable4_ca199_correction.py), [public categories](data/processed/sample_index.csv) | [Category prediction counts](outputs/analysis/efigure9_disease_category_prediction_matrix/disease_category_prediction_matrix.csv), [marker comparison](outputs/analysis/tumor_marker_lr_comparison_minirocket_ridge.csv), [fusion comparison](outputs/analysis/voc_marker_fusion_minirocket_ridge.csv), [corrected CA19-9 statistics](outputs/analysis/etable4_ca199_decimal_correction_2026-09-10/ca199_correction_statistics.csv) | Tabulate predictions by released category. Participant-level clinical-covariate and biomarker comparisons require withheld measurements and histories. |
| How sensitive were results to cohort composition, padding and dates? | [Locked-score analyses](src/analysis/posthoc_final_locked_scores.py), [padding sensitivity](src/analysis/fallback_padded_sensitivity.py), [date-grouped validation](src/analysis/posthoc_final_date_grouped.py), [frozen predictions](outputs/predictions/) | [Score sensitivity analyses](outputs/analysis/posthoc_final_locked_score_metrics_minirocket_ridge.csv), [padding results](outputs/analysis/fallback_padded_sensitivity_all_models.csv), [date-grouped estimates](outputs/analysis/posthoc_final_date_grouped_validation_minirocket_ridge.csv) | Inspect stored aggregates. Reconstructing date groups or padding subsets requires withheld dates or per-participant QC flags. |

The yield scenarios assume high-grade lesion prevalences (*p*) of 1%, 5% and 10% and hold the observed test
sensitivity and specificity fixed. If endoscopy detects all high-grade lesions among those examined, the modeled
number of procedures per case detected is 1/p for universal endoscopy and 1/PPV(p) for endoscopy restricted
to model-positive individuals. PPV(p) is the positive predictive value at the assumed prevalence. The scenario
CSV's `nne` rows report procedures per case for the model-positive strategy.

## Cohort and released material

- Processed signal arrays and 99-feature matrices for **972 participants**, with **777 training** and
  **195 internal-test** participants.
- Opaque public IDs, outcome labels and disease categories, with locked train/test, cross-validation and
  early-stopping memberships preserved. No split or membership was regenerated for distribution.
- Existing nested-CV OOF, final-hyperparameter OOF where available, internal-test and training in-sample
  predictions, plus minimal participant analysis projections and aggregate numerical results.
  Training in-sample predictions are not generalization estimates.
- Existing OOF attention for 777 training participants, distinct from the representative MiniRocket SHAP and
  processed-signal exports for 20 test participants. Complete participant-level SHAP for every model or
  participant is not included.
- All **14 fitted artifacts**: six final candidate models, six threshold/calibrator artifacts, a marker-only
  model and a fusion model, including their fitted inference dependencies.
- Scientific source code, runtime configurations, frozen protocols, method records, corrections and
  privacy-filtered scientific history.

[DATA_DICTIONARY.md](DATA_DICTIONARY.md) defines fields, units, label codes, ordering and membership semantics.
[MODEL_INDEX.json](MODEL_INDEX.json) lists the exact fitted files, checksums and input order;
[MODEL_CARD.md](MODEL_CARD.md) describes score meanings, thresholds and verification coverage.
[RELEASE_MANIFEST.json](RELEASE_MANIFEST.json) is the explicit file allowlist with artifact hashes, schemas
and license scopes. Numerical datasets and results are distinct from finished manuscript tables.

## Reproduce the grouped responses and primary performance

Use the dependency declaration in [environment.yml](environment.yml) and the recorded verification versions in
[RUNTIME_VERSIONS.json](RUNTIME_VERSIONS.json). The commands below use an existing `gcvocs` environment.
The deep-model GPU comparison requires one CUDA device and the recorded runtime contract.

Run these commands from the package root. The first analysis calculates participant quartiles from the processed
float64 signals, including the original padding. It aligns the index by public ID, writes a temporary CSV and
checks it against the packaged reference. To keep the verified table, add `--output` with a new file path.
This post hoc descriptive method was fixed after model freezing, with knowledge of earlier study results,
before the grouped responses were examined. [Grouped analysis provenance](PROVENANCE.md#grouped-sensor-responses-and-public-schema-adaptation)

~~~bash
conda activate gcvocs
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
python -B scripts/run_grouped_sensor_responses.py
PYTHONDONTWRITEBYTECODE=1 python -B scripts/verify_release_models.py --model minirocket_ridge --split test
python -B scripts/verify_primary_metrics.py
~~~

The second command compares fitted-model inference with stored test predictions. The third checks the
195 locked test members and their labels, reads stored `p_raw` with round-trip precision and applies
`p_raw >= threshold_p_raw` (0.3418938786147648). AUROC was 0.922297 and average precision was 0.855444.
The 74 true positives, 97 true negatives, 16 false positives and 8 false negatives give sensitivity
74/82 (90.24%) and specificity 97/113 (85.84%). The check compares the point estimates at saved precision.
The corresponding LR+ (6.3735) and LR− (0.1137) and their frozen intervals are the `lr_positive` and
`lr_negative` rows with `analysis_id=frozen_primary_internal_test_lr`. [Frozen raw-score threshold](outputs/analysis/binary_minirocket_ridge_threshold_mapping.json) · [LR+ row](outputs/analysis/posthoc_final_locked_score_metrics_minirocket_ridge.csv#L22) · [LR− row](outputs/analysis/posthoc_final_locked_score_metrics_minirocket_ridge.csv#L23)

## Historical six-model verification

The recorded six-model comparison uses the explicit GPU runtime for the two deep models:

~~~bash
PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 python -B scripts/verify_release_models.py \
  --model all --split test --deep-runtime frozen_gpu
~~~

**Recorded outcome: exit status 1.** CNN–BiLSTM–Attention's raw maximum absolute difference is
**5.4370611906051636e-6**, exceeding the unchanged **atol=1e-6, rtol=0** comparison.
The other five models—the four classical families and InceptionTime—pass this public-order internal-test
comparison, and threshold decisions match for all six. This is a retained failed score comparison, not an
all-model pass. The command does not refit models or write participant predictions.

The Python entry points are `release_inference.load_model` and `release_inference.predict_scores` in
[release_inference.py](release_inference.py). Loading requires matching [MODEL_INDEX.json](MODEL_INDEX.json)
checksums; use only the authenticated package model files. The API defaults to stored inference behavior;
`frozen_gpu` is an explicit runtime option. Inputs, class order, raw/calibrated score meanings and fixed
threshold conventions are documented in [MODEL_CARD.md](MODEL_CARD.md).

## Verification and reproduction limits

[VERIFICATION.json](VERIFICATION.json) preserves successful and failed checks. Source-model and exported-model
inference agreed exactly on identical authorized inputs, including public row order. Both deep models' stored
CPU wrappers failed to reproduce frozen scores within 1e-6. The separate recorded GPU contract—one normalization
pass, batch size 32 and no warmup—passed in original input order. Public reordering retains the CNN discrepancy
described above. Original input order is withheld for privacy; the original-order GPU result does not establish
a pass for the public-order command. Frozen prediction files remain authoritative and were not replaced.

All 14 exported fitted states and sanitized metadata were preserved. Repeated data/result exports were
byte-identical with the same private identifier key; model reserialization can change pickle container bytes
without changing fitted state. Marker-only and fusion models passed fitted-state, loading and three-row synthetic
inference checks. Participant biomarkers are outside the payload, so participant-level prediction parity for
those two models remains unverified. These checks do not establish behavior on untested inputs.

Inference with final fitted models does not recreate nested-CV OOF predictions. The repository provides the
existing frozen predictions and explanations separately. Historical training and analysis entry points retain
their original contracts, including integer identifiers and private-source requirements; they are not asserted
to run unchanged on the public schema. No training was performed for the release, and bitwise full-study
retraining is not reproduced by these inference checks.

Raw breath recordings, original clinical sources and linkage, exact collection dates/times, original filenames,
per-sample raw paths/hashes and original row order are excluded. Public IDs and positional memberships were
transformed consistently without publishing a correspondence or key. Additional participant demographics,
biomarkers, histories and other clinical covariates are withheld. Full raw preprocessing, date-dependent
analyses and clinical-covariate subgroup/marker analyses therefore cannot be fully reproduced from this payload.
Finished manuscript figures/tables, rendered documents, private visualization assets, execution logs,
editor/agent settings and private operational material are also excluded.

## Licenses and attribution

Original software, associated configurations and technical documentation, and all 14 fitted model/calibrator
artifacts use [Apache-2.0](LICENSE). Approved data and numerical results—including processed signals/features,
public IDs, labels/categories, locked memberships, predictions, explanations and aggregate results—use
[CC-BY-4.0](LICENSE-DATA). These are separate file scopes, not a choice of license for every file.
Both permit commercial reuse, modification and redistribution under their terms.

[LICENSING.md](LICENSING.md) and the manifest give exact path scopes and practical attribution instructions.
Use the project label “Gastric-lesion VOC study,” identify the relevant files and revision or hashes, retain
the applicable license/notices and indicate changes as required. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
preserves upstream attribution and terms; third-party material and separately installed dependencies are not
relicensed as original project work. The grants cover distributed material, not withheld raw/private sources,
manuscripts or finished figures/tables. Scientific limitations describe the evidence and add no research-only
or noncommercial license restriction.

## Provenance

[PROVENANCE.md](PROVENANCE.md) records the original-to-sanitized correspondence for 161 historical commits,
the six annotated sanitized freeze counterparts, and the two collection-date redactions in the preprocessing
protocol. Scientific rules remain unchanged; the documented source-worktree/Git line-ending distinction is
preserved. Historical references can point to deliberately withheld files or original commit identities.
Filtering changes commit identities and may invalidate signatures; this is sanitized history, not an untouched
original. Git timestamps alone do not prove external preregistration or absence of prior result access.

Dated administrative statements elsewhere describe earlier preparation stages; read the licenses and preserved
scientific verification evidence in their stated scopes, including the failed comparisons described above.
