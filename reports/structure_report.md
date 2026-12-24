# Evaluating Hand-Engineered Cloud Structure Against Classical Infrared Predictors

Interpreting subsequent vision model benchmarks requires determining whether performance gains stem from spatial structure itself or from deep representation learning. This analysis evaluates the first question using domain-engineered features and gradient-boosted decision trees.

Structural features add +0.039 PR AUC over environmental predictors alone, compared to +0.010 for the two classical infrared summary statistics. Under a paired bootstrap over storms, the structural gain excludes zero (95% CI [0.009, 0.068]); the classical gain does not ([−0.008, 0.028]).

---

## Sample

The empirical cohort pools all over-water cyclone fixes from the North Atlantic and eastern North Pacific spanning 2000 through 2022. These two basins offer the cleanest label provenance available, because they are the ones with aerial reconnaissance (USAF 53rd WRS and NOAA WP-3D penetration missions). Coverage is uneven, however: the Atlantic is flown routinely and the East Pacific rarely, so many best-track intensities here still rest on Dvorak estimates (see [Experiment A](experiment_a_report.md)).

| Metric | Value |
|---|---|
| Patch sequences extracted | 14,088 cases |
| Complete 4-frame sequences | 13,097 (93.0%) |
| Joined to SHIPS environment | 12,339 |
| RI positives | 880 (7.13%), from 276 independent episodes |
| Seasons | 23 |

Cross-validation partitions all 23 seasons across five grouped folds so that no single storm or seasonal synoptic pattern leaks between training and evaluation splits.

### Patch validation at scale

To ensure our GridSat-B1 re-projection preserves photometric integrity, we regenerated SHIPS' operational cold-cloud fraction predictor directly from extracted numpy patches across 12,517 co-located fixes.

| Metric | NA 2020 only (n = 383) | Full sample (n = 12,517) |
|---|---|---|
| Correlation, % area < −30 °C | 0.9836 | 0.9914 |
| Mean absolute error | 3.64 pct points | 2.49 pct points |

The persistent offset in the 0–200 km brightness-temperature standard deviation reproduces the discrepancy noted in the patch-pipeline report: nominal 200 km disc summaries behave numerically like an effective radius of roughly 100–125 km (+0.07 K bias at 100 km; r = 0.919 at 125 km). It is therefore not a small-sample effect of the 2020 season. Its cause cannot be determined from the CIRA documentation.

## Results

| Model | Features | ROC AUC | PR AUC | BSS |
|---|---|---|---|---|
| Climatology | N/A | 0.5000 | 0.0713 | 0.0000 |
| Environment | 8 | 0.8692 | 0.3759 | 0.1809 |
| Environment + SHIPS IR | 10 | 0.8800 | 0.3863 | 0.1930 |
| **Environment + structure** | 149 | **0.8935** | **0.4153** | **0.2157** |
| Environment + SHIPS IR + structure | 151 | 0.8921 | 0.4089 | 0.2116 |
| Structure only | 141 | 0.8364 | 0.2820 | 0.1149 |

### Contribution over environmental baseline

| Feature block | ΔROC AUC | ΔPR AUC | ΔBSS |
|---|---|---|---|
| SHIPS IR (2 features) | +0.0108 | +0.0104 | +0.0121 |
| **Structure (141 features)** | **+0.0243** | **+0.0394** | **+0.0348** |

Compared against environmental predictors alone, incorporating the full 141-dimensional structural feature suite produces a +0.0394 boost in PR AUC, against +0.0104 for the classical SHIPS infrared pair. Intervals from `scripts/22_gain_intervals.py`, a paired bootstrap on the out-of-fold predictions:

| Difference in PR AUC | Estimate | 95% CI, storms | 95% CI, seasons |
|---|---|---|---|
| SHIPS IR over environment | +0.0104 | [−0.008, 0.028] | [−0.011, 0.031] |
| Structure over environment | +0.0394 | [0.009, 0.068] | [0.003, 0.068] |
| Structure over SHIPS IR | +0.0290 | [0.000, 0.055] | [−0.005, 0.053] |

The structural gain is distinguishable from zero; the classical gain is not. For that reason the two are not summarized as a ratio, whose denominator could be zero. The direct advantage of structure over the SHIPS pair is borderline. The result is consistent with spatial fields preserving convective organization that bulk thresholds such as percent-area colder than −30 °C discard.

Jointly fitting both the 141 engineered features and the legacy SHIPS predictors nudges PR AUC down from 0.4153 to 0.4089. A change of that size is within noise and should not be read as a finding.

## Feature importance

Permutation importance on a single held-out fold, top 15 of 151 features:

| Rank | Feature | Importance | Description |
|---|---|---|---|
| 1 | per12 | 0.1446 | Environment: previous 12 h intensity change |
| 2 | shrd | 0.1016 | Environment: deep-layer shear |
| 3 | pot | 0.0911 | Environment: potential intensity minus current |
| 4 | cohc | 0.0489 | Environment: ocean heat content |
| 5 | **dav_350** | **0.0334** | **Structure: deviation-angle variance, 350 km** |
| 6 | vmax | 0.0152 | Environment: current maximum wind |
| 7 | azspread_100_300 | 0.0112 | Structure: azimuthal spread |
| 8 | cold100_300_lt50 | 0.0109 | Structure: outer cold cloud |
| 9 | ring300_500_min | 0.0094 | Structure: outer minimum BT |
| 10 | **core_min_d3h** | **0.0088** | **Structure: 3 h change in core minimum** |
| 11 | dav_200 | 0.0087 | Structure: deviation-angle variance, 200 km |
| 12 | ring0_50_mean | 0.0078 | Structure: inner mean BT |
| 13 | ring0_50_min | 0.0073 | Structure: inner minimum BT |
| 14 | **cold0_100_lt30_d3h** | **0.0067** | **Structure: 3 h change in inner cold cloud** |
| 15 | ring50_100_mean | 0.0063 | Structure: intermediate mean BT |

Three patterns stand out, with the caveat that one fold gives no measure of their stability:

- Outer-core deviation-angle variance (`dav_350`) emerges as the dominant structural predictor, ranking fifth behind large-scale shear and intensification history. By measuring gradient vector alignment rather than absolute isotherms, DAV captures how axisymmetric the cloud field is.
- Intermediate ring diagnostics (azimuthal spread and cold-cloud coverage between 100 and 300 km) rank above inner-core cold points here, in line with observational work linking convective ring consolidation to intensification.
- Three-hour structural differentials (`core_min_d3h`, `cold0_100_lt30_d3h`) appear in the top 15, suggesting that short-term structural change carries some signal even under coarse 3-hourly satellite sampling.

## Calibration and operating points

Reliability of the all-features model (environment + SHIPS IR + structure) across equal-count deciles:

| Bin | Cases | Mean forecast | Observed rate |
|---|---|---|---|
| 1 | 1234 | 0.0001 | 0.0008 |
| 5 | 1234 | 0.0031 | 0.0154 |
| 7 | 1234 | 0.0139 | 0.0308 |
| 9 | 1234 | 0.1010 | 0.1459 |
| 10 | 1233 | 0.3979 | 0.3966 |

Decile reliability diagrams show good agreement at the top decile (bin 10 predicted 0.398 vs observed 0.397), but systematically under-predict moderate marginal probabilities across intermediate deciles 5 through 8. While isotonic regression or Platt temperature scaling would be necessary before issuing raw probabilistic guidance to NHC forecasters, monotonic ranking across out-of-fold evaluations remains unaffected.

Operating points across decision thresholds:

| Threshold | POD | FAR | CSI |
|---|---|---|---|
| 0.10 | 0.672 | 0.669 | 0.285 |
| 0.15 | 0.591 | 0.622 | **0.300** |
| 0.20 | 0.514 | 0.584 | 0.298 |
| 0.30 | 0.399 | 0.524 | 0.277 |

At a decision threshold of 0.15, the model attains its peak Critical Success Index of 0.300 (probability of detection 0.591; false alarm ratio 0.622). In practical emergency management terms, roughly six out of ten RI watches trigger false alarms—an operational penalty common to rapid intensification forecasting given the severe 7% climatological class imbalance.

## Reconciliation with published literature

McNeely, Lee, Wood & Hammerling (*J. Appl. Meteor. Climatol.* 2020) evaluated the ORB feature suite from GOES infrared and reported accuracy "comparable to classifiers using environmental predictors alone", noting that "more complex nonlinear machine learning methods did not perform better than the linear logistic lasso model".

Evaluating model performance across metrics explains the apparent divergence:

| Model class | Metric | Environment | + Structure | Gain |
|---|---|---|---|---|
| Logistic lasso | Accuracy | 0.9287 | 0.9317 | +0.0030 |
| Logistic lasso | PR AUC | 0.3190 | 0.3928 | +0.0738 |
| Logistic lasso | BSS | 0.1554 | 0.2133 | +0.0578 |
| Gradient boosting | Accuracy | 0.9310 | 0.9318 | +0.0009 |
| Gradient boosting | PR AUC | 0.3759 | 0.4153 | +0.0394 |
| Gradient boosting | BSS | 0.1809 | 0.2157 | +0.0348 |

Evaluating performance discrepancies through dual metric lenses reconciles McNeely et al.'s negative conclusions. Scored by raw classification accuracy, adding structural predictors yields negligible gains (+0.0030 for lasso, +0.0009 for gradient boosting). Yet evaluated on PR AUC, those identical feature splits deliver substantial gains (+0.0738 and +0.0394). When non-events account for nearly 93% of all cases, trivial majority-class classifiers saturate accuracy benchmarks, rendering ranking improvements undetectable.

Linear lasso actually benefits more from structural augmentation (+0.0738) than tree ensembles (+0.0394), since non-linear gradient boosters already exhaust much of the environmental signal. Furthermore, abating deviation-angle variance—absent from McNeely's original ORB feature inventory—erodes 20% to 41% of structural gains. This suggests that metric choice and vortex-symmetry features both contribute to the divergence; testing it directly would require reimplementing ORB.

## Comparison with convolutional representations

To determine whether convolutional neural networks outperform domain-engineered features on this dataset, a 391k-parameter CNN (quarter-width ResNet with GroupNorm, taking 4-frame sequences as input channels) was trained on the same 12,339 cases across identical season-grouped folds (40 epochs per fold, 29 minutes total compute time on an RTX 4060).

### Isolated comparison

Out-of-fold evaluations for standalone models:

| Model | ROC AUC | PR AUC | BSS |
|---|---|---|---|
| Structure only (141 features) | 0.8364 | 0.2820 | 0.1149 |
| CNN only (391k parameters) | 0.8153 | 0.2517 | 0.1076 |

In isolated evaluation, hand-engineered features outperform the CNN by 0.0303 PR AUC (0.2820 versus 0.2517; 95% CI [0.001, 0.058] over storms). The interval barely excludes zero and covers one training seed.

### Stacking with environmental predictors

Evaluations combining imagery signals with environmental predictors:

| Configuration | PR AUC | Gain over environment |
|---|---|---|
| Environment baseline | 0.3759 | N/A |
| Environment + SHIPS IR (2 features) | 0.3863 | +0.0104 |
| Environment + structure (141 features) | 0.4153 | +0.0394 |
| Environment + CNN probability | 0.3860 | +0.0101 |
| Environment + CNN embedding (64-d) | 0.3739 | −0.0020 |
| Environment + structure + CNN | 0.4044 | +0.0285 |

Fusing the CNN's predicted probabilities with tabular environmental variables adds +0.0101 PR AUC (95% CI [−0.004, 0.024]), about the same as the two classical SHIPS predictors (+0.0104); neither is distinguishable from zero. Passing unconstrained 64-dimensional CNN latent embeddings directly into the booster gives no gain over the environmental baseline (0.3739 vs 0.3759). Appending CNN features onto our 141-feature structural set lowers PR AUC from 0.4153 to 0.4044 (difference −0.0109, 95% CI [−0.021, 0.000]). That offers no sign that the CNN adds information beyond the structural set.

### Interpretation of model comparisons

These findings do not establish an absolute ceiling on deep learning approaches; they reflect an initial architecture evaluated without pretraining or extensive hyperparameter optimization.

However, the results suggest that model capacity is not the primary constraint. In a dataset with 880 positive cases from 276 independent episodes, deep networks must infer spatial and physical priors from limited training signals. In contrast, domain-engineered features directly encode meteorological priors, including azimuthal symmetry, radial gradient distribution, and core structure.

This supports allocating project resources toward self-supervised pretraining on broader unlabeled imagery and higher-cadence data extraction, rather than extensive architectural searches on small supervised datasets.

## Methodological notes and caveats

- Scope is restricted to the two basins with reconnaissance (North Atlantic routinely, East Pacific rarely). Generalization across satellite-only basins requires systematic transfer evaluations.
- Sample contains 880 positive cases from 276 independent episodes in 240 storms; differences between models below roughly 0.03 PR AUC are generally not resolvable. The intervals do not include training-set or seed variance, so they are if anything too narrow.
- SHIPS environmental predictors are analysis values rather than operational forecast outputs, providing an idealized baseline for both comparison groups.
- Structural feature specifications (radii, thresholds, wavenumbers) were defined a priori from existing literature rather than tuned on this dataset.

## Reproducibility

```bash
python scripts/13_merge_shards.py --out recon_2000_2022 --tags recon_2000_2002 ...
python scripts/08_validate_patches.py recon_2000_2022
python -u scripts/10_structural_features.py --tag recon_2000_2022
python -u scripts/11_structure_baseline.py --tag recon_2000_2022 --group SEASON --importance
python -u scripts/22_gain_intervals.py --tag recon_2000_2022   # after 12 and 19
```

Execution runs on standard CPU hardware. Feature extraction processes approximately 340 cases per second, completing the pipeline within several minutes once patch files exist.
