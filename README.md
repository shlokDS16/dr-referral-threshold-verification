# Local label budgets for verifying AI diabetic retinopathy referral thresholds: evidence from Brazilian and Chinese cohorts

Analysis code, frozen analysis plan with its addendum, and aggregate result tables. Authors: Shlok Goenka, Aryan Hundia, Vijayashree J, Jayashree J.
Repository: https://github.com/shlokDS16/dr-referral-threshold-verification . Archive: https://doi.org/10.5281/zenodo.24579566 .

## Contents
- `research/prereg/`: the analysis plan and addendum (unchanged bytes) and the declared cells and source thresholds.
  SHA-256 of the plan: `e6e9e671f2ce8993a4649ff1b033460021abb229c568529b58b8b116399ede1d`; of the addendum:
  `c4f8da627655fa8c7c9a3a6fe02c0b6447dcebde9d6456cbb32dbb289dfbe871`.
- `analysis/`, `src/`, `shared/scorebank/src/`: grader training, scoring, analysis, disclosure filters, tables and figures.
- `tables/`, `results/`, `figures/tables/`: aggregate outputs after disclosure control.

## Analyses added after review (post hoc, 27 November 2026)
Added to this repository after the archived Zenodo version, which does not contain them.
- `src/s21/`: ledger extraction, bound check, source-test recalibration, DeepDRiD operating characteristics, patients not
  drawn for verification, image-level versus patient-level calibration, and an independent re-computation check.
- `tables/summary_s21.csv`, `results/posthoc_open/`: open-data results only. No BRSET or mBRSET output of these analyses
  is deposited.
The scripts need the score bank, which is not distributed. They decide no hypothesis and replace no frozen result.

## Licence
MIT (see `LICENSE`). It does not change the terms of the source datasets.

## Data access
No images, patient-level or image-level rows, model scores or weights are included. DeepDRiD, IDRiD, SUSTech-SYSU and DDR
are obtained from their publishers. BRSET and mBRSET require credentialed access through PhysioNet. APTOS 2019 data were
used only to train and select graders and nothing derived from them is included.

## Disclosure control
Any count of 1 to 10 patients from BRSET or mBRSET, including counts obtainable by difference, is suppressed. Cells read
`withheld`. The miss-count families (`d_miss_*`, `missed_per1000`) of those strata are not released.
The synthetic validation and planning scripts contain constants derived from credentialed data. They are not
included and stay with the authors.

## Differences from the working copies
Local absolute paths are shown as `<PROJECT_ROOT>` or `<HOME>`. File hashes recorded at the freeze refer to the
original bytes.
Scripts that read credentialed or local inputs do not run from this tree alone.
