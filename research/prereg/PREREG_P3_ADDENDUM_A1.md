# PREREG_P3_ADDENDUM_A1: addendum A1 to the frozen PREREG_P3.md v0.3 (Paper A)

Status: DRAFT v0.3 (to be hashed as a FILE row before the engine hash). Date: v0.1 Wed Nov 25 08:29 IST 2026; v0.2 Wed Nov 25 08:40 IST 2026; v0.3 Wed Nov 25 08:45 IST 2026 (`date`). Author: seat STs7 (methods and statistics, E3; controller FR-A-S07). Not a registry entry: once hashed this is "fixed in advance in a time-stamped project file". PREREG_P3.md is never edited (07 s.5.1 rule 1); where this addendum and PREREG_P3.md differ on a frozen item, PREREG_P3.md wins and the difference is a DEVIATIONS.md row. Origin: GATE P3 findings P3-F07 and P3-F08 (runs\gate-audits\P3-2026-11-25.md lines 41-42): items 8, 10, 13 and 14 of 07 s.5, paired-difference intervals (BAR-09), the claim class of item 0, and the list of held-out-dependent selections. Branch (h) is recorded as an addition in research\DEVIATIONS.md D-S07-8, whose wording D-S07-9 amends (cohorts where K4 holds).

Data seen for this task: none new. The earlier exploratory read is the one PREREG s.0 and DEVIATIONS D-PILOT-1..9 state: the pilot read target labels and scores at aggregate level (D2 convnext_tiny seed 0). This seat read no parquet, label file, credentialed record or key; it opened only committed text and ran one synthetic arithmetic script (s.3). No engine run on real data exists at this time.

| change table | section | answers |
|---|---|---|
| v0.1 written 08:29 IST | s.1 to s.8 | P3-F07, P3-F08; BAR-09; 07 s.5 items 0, 8, 10, 13, 14 |
| v0.2 RA-01 | s.2 row S12; Methods sentence now lists S8 | REDTEAM_ADDENDUM_A1_RTs7.md RA-01 (P3-F08, P3-F09) |
| v0.2 RA-02 | s.4 rewritten: named per-resample statistics and formulas; C3d has no interval; standardized prevalences have no interval | RA-02 |
| v0.2 RA-03 | s.6 last paragraph and s.7: Delta defined, unmatched pattern, precedence order, T-f and T-h closed | RA-03 |
| v0.2 RA-04 | s.5 ledger: `{{key|fmt}}` only, addressable fields, own keys for p_cert and MC SE, status set of the skill plus a `label` column, one freeze_hash definition, fill_ledger.py path | RA-04; controller ruling (CLAUDE.md:19-20) |
| v0.2 RA-05 | header, s.6, s.7: branch (h) cited as DEVIATIONS D-S07-8 (addition); wording aligned to the D-S07-8 text | RA-05; controller ruling |
| v0.2 RA-06 | s.3 rule: no "at least m per 1,000" statement for any m other than 10; X-12 status `exploratory`; s.8 | RA-06; controller ruling |
| v0.2 RA-07 | s.2 wording rule and s.5 table headings; D4 `secondary` means "not confirmatory" | RA-07 |
| v0.2 RA-08 | s.7 title templates: no causal verb, no negative framing, each word tied to a ledger key | RA-08 |
| v0.2 RA-09 | s.3 prose: DeepDRiD pi 0.1504, K_min 120 for even N and 121 for odd N; s.6 K5 row cites the frozen test | RA-09 |
| v0.2 RA-10 | s.6 row "not resolved from zero"; comparator (10) "no interval; two readings shown" | RA-10 |
| v0.3 NEW-1 | s.6 branch (h), s.7 T-h1 and T-h2 keep "in every cohort where K4 holds" and cite D-S07-9; closure rule 2 example replaced | NEW-1; controller ruling, DEVIATIONS D-S07-9 |
| v0.3 NEW-2 | s.7 row T-e: descriptive wording keyed to v_p1, v_p2, k1_pass, 17 words; closure rule 4 covers it | NEW-2 |
| v0.3 NEW-3 | s.5 freeze_hash: basis of the manifest hash (CRLF working copy, D-S06-1) separated from the FILE-row hashes (D-S06-2); one DECISIONS.md record per run | NEW-3 |
| v0.3a NEW-4 (controller FR-A-S07) | s.6 branch (h): the clause "cohorts where K4 fails carry no H3 statement in any branch" deleted and replaced by "this K4 qualifier defines branch (h) only; H3 itself stays as frozen" | NEW-4 (REDTEAM_ADDENDUM_A1_RTs7.md, Re-check v0.3); DEVIATIONS D-S07-10 |

## 1. Claim class (07 s.5 item 0; extends PREREG s.0 line 7 and s.11 line 107)
No claim of Paper A is causal or mechanistic. Each central claim is one of the classes below, and the paper names the class where the claim is made.

| claim | class | what it is | what it is not |
|---|---|---|---|
| H1 validity (s.11 line 107; s.3 K1 real) | descriptive, design-based (repeated sampling within a finite cohort) | frequency with which the returned threshold has full-stratum sensitivity below 0.90, a property of the rule checked against its exact value | a statement about any cohort not analysed; not a clinical-outcome claim |
| H2 certification increment Delta_P1 at n*_s (s.1) | descriptive estimation (expected extra referrals per 1,000 screened, per cohort and cell) | an estimate with an outer-bootstrap interval, with p_cert beside it | not a prediction for another site; not a test |
| H3 magnitude statement (s.9 line 81) | descriptive, interval-based | "at least 10 per 1,000" in a cohort only if the lower limit exceeds 10 | no inference to a population of sites |
| Decomposition (s.5) | accounting identity, descriptive | three magnitudes (offset, discreteness, information cost) with intervals | no mechanism: no shift term, no "because"; the offset contains the image-to-patient unit change (s.5 line 45) |
| Producer's and consumer's risk (s.4) | descriptive, exact finite-population quantities | exact values with replicate checks | |
| K1 to K8, K6b readings (s.10) | decision rules on descriptive quantities | each fixes what the paper says on pass or fail | not tests of a scientific hypothesis |
| Planning table (s.9 line 76) | predictive (planning projection under a binomial or hypergeometric model and an assumed prevalence) | labels per site needed for a certificate or a keep at stated prevalence, checked against replicate frequencies in the closest-prevalence cohort | not a guarantee that a clinic at another prevalence, camera or grader behaves so; hedged as a projection |
| Screen-negative audit (C3d) and image-versus-patient (C3e) | compared policies / replication, descriptive | credited to prior work (s.9 lines 77-78) | no novelty claim for the design |
| Benefit side (K7) | descriptive arithmetic in clinical units | missed and extra referrals per 1,000 at stated prevalences | no claim of clinical effectiveness, patient outcome or regulatory readiness (VERDICT rule 6) |

Population and untested settings (item 15 of 07 s.5): the populations are the graded patients of DeepDRiD, BRSET Canon, BRSET Nikon and mBRSET as defined in s.6. Untested: other cameras, countries, graders, prevalences, other backbones than the declared D2 and D4 cells, target sensitivities other than 0.90, delta other than 0.05, local labels from a different grading process than the reference. Claims are per cohort and never "at any new site" (VERDICT A5; PREREG line 7).

## 2. Held-out-dependent selections (P3-F08; extends PREREG s.0 line 4 and DEVIATIONS lines 7-29)
"Held-out" here means: the target cohorts (DeepDRiD, BRSET, mBRSET) labels or scores were read, at aggregate level, by any team seat before the choice. Complete list known to this seat; "unknown" marks what no file records.

| # | choice | read before choice | source row | status |
|---|---|---|---|---|
| S1 | Topic and estimand family: N3 (verification of the deployed threshold), reframed from "premium against the oracle" to the certification increment against keeping t0, with p_cert, the producer's-risk side and the decomposition | pilot aggregates on D2 cnx_t s0 (PILOT_READING.md; A-D010 cites "pilot N3 negative-publishable") and the council votes | DECISIONS A-D010, A-D013, A-D014, A-D015 (A-D017 owner-accepted) | held-out-dependent |
| S2 | No-certificate rule (a draw with k < 29 keeps t0, p_decline printed) and the keep-t0 default | M = 20 smoke run on real cohorts | DEVIATIONS D-PILOT-4; line 17 countersign says D-PILOT-2 and D-PILOT-4 were fixed after the smoke run | held-out-dependent (fixed in PREREG s.2 as the three-outcome protocol) |
| S3 | Source t0 drops the 59 `train_excluded` D2 select rows | M = 20 smoke run (t0 0.914811 with them, 0.908377 without) | D-PILOT-2 | held-out-dependent in timing; a source-side rule, no target label enters t0 |
| S4 | Score = logit_k2 | none beyond rank argument | D-PILOT-3 | not held-out-dependent (float saturation argument) |
| S5 | Patient aggregator: maximum primary; mean and one-image-per-patient as sensitivity | the pilot computed max and mean variants on the same split (D-PILOT-9) | PREREG s.6 line 53 | UNKNOWN whether the choice followed the pilot comparison; treated as held-out-dependent |
| S6 | Stratum definitions (BRSET split by camera value, DeepDRiD all hospitals pooled, mBRSET all images, both-camera patients assigned by majority) and the pool cap floor(N_s / 2) | pilot patient counts (counts.csv) and cap values (DeepDRiD 164, mBRSET 643 in the pilot) | D-PILOT-8, D-PILOT-9; D-S05-1 | held-out-dependent |
| S7 | K1 synthetic shapes (prevalences, sensitivity at t0, flagged shares, pool caps) | pilot aggregates, "a design shape" | PREREG line 4; D-S05-2 | held-out-dependent; the n*_s values printed (573, 604, 160, 75) are illustrative, and the team has seen them |
| S8 | K1 synthetic criterion (M = 100,000, tolerance 0.003) | the M = 10,000 synthetic result (no real data) | D-S05-2 | decided after seeing a synthetic result; no target data |
| S9 | Kill-line and branch thresholds named in KILL_PILOT_PLAN.md (10 and 50 per 1,000, 60 referable patients, 0.95 margin) | committed at a93c9ab, 2026-11-25 00:20:57 IST, before the pilot results (f0a7dee 00:32:06); the header text "~00:50 IST" is wrong and the commit stamp governs | KILL_PILOT_PLAN.md lines 38-46 | fixed before the pilot (no external source for the values, s.3) |
| S10 | Whole-set label counts in DATA_AUDIT s.1 | dataset-level published or card aggregates | DATA_AUDIT s.1 lines 8-16 | seen; not counts of the confirmatory strata |
| S11 | Engine readings D-S07-1 to D-S07-8 and the options X-01 to X-11 | none (no real-data run exists) | DEVIATIONS lines 26-33; EXPLORATORY.md | not held-out-dependent |
| S12 | Every PREREG constant NOT named in KILL_PILOT_PLAN.md (a93c9ab): the n grid and the 0.95 in the n*_s rule, M = 10,000 and 20,000 and the top-up rules, B and M_inner, the K1 tolerance 0.055 and the 0.045 and 5,000 triggers, the K3 floor of 5 per 1,000 and ratio 0.5, the benefit prevalences {0.05, 0.10, 0.20}, the planning prevalences, the retention of C3d and C3e | PREREG v0.1 was written 2026-11-25 02:29 IST, after the pilot read (00:32) | PREREG line 3 | fixed after the aggregate read; no pilot value enters any of these (PREREG s.0), but the choice time follows the read |

Not held-out-dependent, stated for completeness: the confirmatory strata counts N_s, K_s, pi_s and n*_s (first confirmatory read is strata_counts.py at P4, PREREG s.2 line 21), the engine outputs, every P4 number, the primary cell (chosen at the cutoff from source-validation AUC, s.8).

Consequence. The confirmatory family is "pre-specified" (fixed in advance in a time-stamped project file), not "blind confirmatory": the design and the estimand were shaped after an aggregate read of one cell of the same cohorts. Wording rule for the abstract, Methods and cover letter: write "pre-specified analysis plan, fixed in advance in a time-stamped project file, after an exploratory pilot on aggregate scores"; never "blinded", never "preregistered". Table headings and text that carry the ledger label `confirmatory` read "pre-specified (confirmatory)" so that the word never stands alone. Methods lists S1, S2, S3, S5, S6, S7, S8 and S12 in one sentence each, with S8 worded "the synthetic validity criterion was adopted after the first synthetic run" (P3-F09). The pilot values are never quoted in the paper (PREREG line 109).

## 3. Power and minimum detectable effect verdicts (07 s.5 item 8; extends PREREG s.9 lines 76 and 81, s.10 K1, K4, K5)
Prospective only; no post-hoc power. Inputs: DATA_AUDIT s.1 whole-set counts as upper bounds (DeepDRiD 500 patients, 864 referable images; BRSET 8,524 patients, 925 referable images split over two camera strata; mBRSET 1,291 patients, 862 referable images) and synthetic grids. Referable counts in images bound referable patients from above only for BRSET and mBRSET; for DeepDRiD the bound is 500 patients. Stratum-level N_s, K_s are unknown until strata_counts.py (P4). Script: C:\Users\Shlok\AppData\Local\Temp\claude\e1aad2921f376fd3\ef188e32-199e-4e5e-9685-f85cb857366c\scratchpad\sts7\mde.py, output mde_out.txt in the same folder (scipy exact binomial and beta; no project data). The red-team seat recomputed Tables 3a to 3d with its own script (REDTEAM_ADDENDUM_A1_RTs7.md, answer 3): all numbers reproduce.

Table 3a, labels needed for a certificate (s.9 planning table basis; n*_s rule): pi = referable patient share.

| pi | n for P(k>=29) = 0.50 | n for P(k>=29) = 0.95 | smallest N_s so that n95 <= floor(N_s / 2) |
|---|---|---|---|
| 0.04 | 717 | 955 | 1,910 |
| 0.05 | 574 | 763 | 1,526 |
| 0.07 | 410 | 544 | 1,088 |
| 0.10 | 287 | 379 | 758 |
| 0.15 | 191 | 251 | 502 |
| 0.20 | 144 | 187 | 374 |
| 0.25 | 115 | 149 | 298 |

Table 3b, K5: K_s x floor(N_s / 2) / N_s >= 60 requires K_s of at least 120 for even N_s (N 200, 400, 500, 1,000) and 121 for odd N_s (for example N 1,291). K5 is a gate, not a power statement.

Table 3c, resolution of S_s(t0) with exact Clopper-Pearson intervals (referable patients as units; s.3 line 32), for the K4 reading "below 0.90" and "lower bound at least 0.95":

| K referable | half-width of the two-sided 95% interval at S = 0.90 | smallest observed S with one-sided lower bound >= 0.90 | smallest observed S with lower bound >= 0.95 |
|---|---|---|---|
| 60 | 0.084 | 0.983 | 1.000 |
| 100 | 0.064 | 0.960 | 0.990 |
| 120 | 0.058 | 0.950 | 0.992 |
| 200 | 0.044 | 0.940 | 0.980 |
| 400 | 0.031 | 0.927 | 0.970 |
| 800 | 0.021 | 0.919 | 0.964 |

Table 3d, operating characteristic of the K1 real rule (s.3 line 30 (ii), read on P1_exact and P2_exact only, D-S07-2): pass iff the one-sided 95% Clopper-Pearson upper bound of the replicate frequency of V is at most 0.055 (probability of passing, binomial replicate noise only):

| V of the rule | M = 5,000 | M = 10,000 | M = 100,000 |
|---|---|---|---|
| 0.03 | 1.000 | 1.000 | 1.000 |
| 0.04 | 1.000 | 1.000 | 1.000 |
| 0.05 | 0.465 | 0.718 | 1.000 |
| 0.055 | 0.048 | 0.049 | 0.050 |
| 0.06 | 0.001 | 0.000 | 0.000 |
| 0.07 and above | 0.000 | 0.000 | 0.000 |

Monte Carlo SE of a probability at M: 0.0050 (10,000), 0.0035 (20,000), 0.0016 (100,000), worst case.

Verdict table (what the design resolves):

| estimand or statement | resolves | does not resolve | verdict |
|---|---|---|---|
| H1 validity (K1 real) | a rule with V >= 0.06 is flagged with probability near 1 at M >= 5,000; a rule with V <= 0.04 passes with probability near 1 (Table 3d). An exact rule with V_exact in (0.045, 0.05] can false-fail at M = 10,000 (0.718 pass at V = 0.05), which the frozen top-up to M = 100,000 for V_exact > 0.045 removes (s.3 line 30) | a violation of V between 0.050 and 0.055 (inside the tolerance, by design) | confirmatory: resolves a violation of 0.01 or more above 0.05 |
| H2 Delta_P1 at n*_s | an estimate with an outer-bootstrap interval; the width cannot be stated before P4 because it depends on N_s, K_s and the score distributions, none read | any pre-stated effect size | estimation, no power claim; "confirmatory" for H2 means the estimand, cell, n*_s rule and interval method are fixed, not that a size is guaranteed resolvable |
| H3 "at least 10 per 1,000" per cohort | the statement is made only if the lower 95% limit exceeds 10; with bootstrap standard error s (known only at P4), under a normal approximation the statement succeeds with probability 0.5 at Delta = 10 + 1.96 s and 0.80 at Delta = 10 + 2.8 s | an increment below 10 + 1.96 s | confirmatory only as a decision rule; resolves at 10 + 2.8 s (80%); a smaller Delta is reported as an interval without the statement |
| Decomposition terms (s.5) | each term with its interval | the K3 ratio when Delta_P1 < 5 per 1,000 (not computed, s.5 line 49) | descriptive with intervals |
| K4 first sentence (S_s(t0) below 0.90 versus lower bound at least 0.95) | with K = 200 a median-over-seeds S_s(t0) of 0.94 or less is not distinguishable from 0.90 by a one-sided 95% bound; the K4 reading uses the finite-stratum value S_s(t0) itself (s.10 line 91) and the interval is descriptive | an exact threshold at 0.90 from a sampled K | descriptive; the decision rule is on the point value as frozen |
| Planning table (Table 3a) | n for a certificate at each prevalence | the actual n*_s of the cohorts | descriptive until strata_counts.py |
| K5 | whether a stratum holds at least 120 referable patients (121 at odd N_s) | the sensitivity of anything | gate |

Upper-bound reading from DATA_AUDIT s.1: DeepDRiD has at most 500 patients, so floor(N / 2) is at most 250. n95 at pi 0.15 is 251, above the cap 250, so a certificate at n95 requires pi of at least 0.1504 (the smallest pi with n95 at most 250); below that the estimand is reported at floor(N_s / 2) flagged "below n*_s" (s.2 line 21). BRSET has at most 8,524 patients over two cameras and at most 925 referable patients in all (referable images bound referable patients), so pi for BRSET as a whole is at most 925 / 8,524 = 0.1085; n95 at pi 0.10 is 379, within the cap; whether either camera stratum reaches K = 120 is unknown (the 925 bounds both strata together). mBRSET has at most 1,291 patients and 862 referable images, pi at most 0.6677; cap at most 645. These are bounds, not expectations.

The 10 per 1,000 margin (PREREG s.9 line 81, s.10 K4 line 90, KILL_PILOT_PLAN.md lines 44-46): I found no clinical, programme or guideline source for the value in the committed project rows; the only provenance is the kill pilot plan (a93c9ab, before the pilot results) and the R01 text (codex\R01_substitute_P2.md:143). It is a design choice, labelled as such in the paper: "a margin chosen by the authors before the pilot, not derived from a programme standard". Arithmetic that gives it meaning without claiming a source: 10 extra referrals per 1,000 screened is one percentage point of screened patients, equal to 20%, 10% and 5% of the referable cases per 1,000 at prevalences 0.05, 0.10 and 0.20 (script section F). No DOI is supplied; none is invented.

Margin rule (controller ruling; closes the rescue hazard RA-06). The paper makes no statement of the form "at least m extra referrals per 1,000" for any m other than 10, in the abstract, the text, a caption or a table note. A display of lower limits of Delta_P1 at margins 5 and 20 (EXPLORATORY X-12, status `exploratory`, family F-EXPL) may appear only in a supplementary table, labelled exploratory, with no sentence built on it. It can never replace a failed H3 statement at 10.

## 4. Paired differences against comparators (BAR-09; extends PREREG s.2 line 24 and s.9)
All differences are computed on the same calibration draws and the same stratum, per cohort and cell, in two units: referrals per 1,000 screened and missed referable patients per 1,000 screened, at the cohort's own prevalence (s.9 line 75). Standardized prevalences (pi in {0.05, 0.10, 0.20}) are point arithmetic on these quantities and carry no interval. Interval method for every statistic below: the outer patient-cluster bootstrap of s.3 line 31 (patients of the stratum resampled with replacement, t0 fixed, M_inner inner draws per resample), 95% percentile interval, B = 2,000 (primary cell) or 1,000 (other cells). Exact intervals are used only for S_s(t0) (Clopper-Pearson) and audit counts. A statistic the bootstrap does not carry is reported as "point difference, no interval" and says so in the table note; nothing in this section may be added to the engine after its hash.

Per-resample primitives that the outer bootstrap must carry (resample b has N_b patients, K_b referable, pi_b = K_b / N_b; t_P1 and t_P2 are the thresholds returned by P1_exact and P2_exact on an inner draw; E over inner draws is conditional on a certificate, k >= 29; S_b(t) and Q_b(t) are the full-resample sensitivity and referrals per 1,000):
- q_p1 = E[Q_b(t_P1)]
- q_youd = Q_b(t_Y) and q_d05 = Q_b(t_0.5), with t_Y and t_0.5 the max-Youden and default-0.5 thresholds from the source select set, fixed (s.2 comparator 9)
- m_p1 = E[1000 pi_b (1 - S_b(t_P1))] and m_p2 = E[1000 pi_b (1 - S_b(t_P2))]
- m_t0 = 1000 pi_b (1 - S_b(t0)); m_youd and m_d05 likewise at t_Y and t_0.5; m_orc = 1000 pi_b (1 - S_b(t_b*)) with t_b* the oracle of resample b
- refer-all has q = 1000 and m = 0; refer-none has q = 0 and m = 1000 pi_b (no primitive needed).

Statistics already in engine_boot STATS (delta_p1, delta_p2, offset, discreteness, information cost, k3 ratio) give, without new primitives: d_ref_p1_p2 = delta_p1 - delta_p2; d_ref_p1_rand = discreteness; d_ref_p1_orc = offset + delta_p1 (identity of s.5: E[Q(t_P1)] - Q(t_b*) = (Q(t0) - Q(t_b*)) + Delta_P1). The statistics that are NEW per resample and must be added to the bootstrap before the engine hash (names are binding; each is the difference of the primitives named):

| new statistic | formula per resample b | comparator of s.2 line 24 |
|---|---|---|
| d_miss_p1_t0 | m_p1 - m_t0 | (1) |
| d_miss_p1_p2 | m_p1 - m_p2 | (2) |
| d_ref_p1_youd | q_p1 - q_youd | (9) |
| d_miss_p1_youd | m_p1 - m_youd | (9) |
| d_ref_p1_d05 | q_p1 - q_d05 | (9) |
| d_miss_p1_d05 | m_p1 - m_d05 | (9) |
| d_ref_p1_all | q_p1 - 1000 | (8) |
| d_miss_p1_none | m_p1 - 1000 pi_b | (8) |
| d_miss_p1_orc | m_p1 - m_orc | (7) |

That is nine new difference statistics on nine primitives (q_p1, q_youd, q_d05, m_p1, m_p2, m_t0, m_youd, m_d05, m_orc). If the engine seat adds only some, the rest are "point difference, no interval". Conditional on a certificate only; the unconditional version (declined draws substitute t0) is point only.

| comparator of s.2 line 24 | paired quantity (guaranteed rule minus comparator) | interval | status |
|---|---|---|---|
| (1) t0 unchanged | Delta_P1 (referrals) and d_miss_p1_t0; Delta_P1 IS the primary estimand H2 | bootstrap | confirmatory (H2, H3 as frozen); d_miss_p1_t0 secondary |
| (2) P2 exact certify-always | d_ref_p1_p2 and d_miss_p1_p2 | bootstrap | secondary |
| (3) P1 | the guaranteed rule itself | | primary object |
| (4) randomized exact, both forms | discreteness (= d_ref_p1_rand) and the K3 ratio | bootstrap (k3_ratio_p1) | confirmatory only as the K3 kill-line statistic (s.5 line 49); otherwise descriptive |
| (5) decline rule | none: P1 and P2 differ only by the decline rule in k < 29 draws; reported through p_cert | | descriptive |
| (6) Wilson lower-bound rule | difference in miss share | none (not on the same draws, EXPLORATORY X-02): "marginal only" | exploratory (s.11) |
| (7) oracle t_s* | d_ref_p1_orc (identity) and d_miss_p1_orc | bootstrap | descriptive (non-deployable) |
| (8) refer-all, refer-none | d_ref_p1_all and d_miss_p1_none | bootstrap | descriptive (trivial baselines, BAR-08) |
| (9) max-Youden and default 0.5 from the source select set | d_ref_p1_youd, d_miss_p1_youd, d_ref_p1_d05, d_miss_p1_d05, with S_s of each fixed threshold and its exact Clopper-Pearson interval | bootstrap and exact | descriptive |
| (10) screen-negative audit (C3d) | referrals and label counts at equal miss share, as in D-PILOT-6 | NONE: C3d is not drawn on the same calibration draws and has Monte Carlo repetitions only; "no interval; two readings shown" (certificate-only and keep-t0 fallback) | descriptive |

No new confirmatory test is added. No p-value is reported for any paired difference; no "significant" from interval overlap (BAR-09). Multiplicity: the confirmatory family is unchanged (H1, H2, H3 and the K-lines; PREREG line 107; H3 is per cohort, so no adjustment). Secondary and descriptive differences carry no adjusted p-value and no family-wise claim. Backbones are never ranked and differences between backbones are not computed (s.1 line 16).

## 5. Ledger specification (07 s.5 item 10; extends PREREG line 109 and s.12)
Files (08 s.1.2 order; a key may not appear in two files): tables\summary.csv (primary: status `confirmatory`), tables\summary_secondary.csv (required, header only if empty), tables\summary_derived.csv (derived counts and arithmetic), tables\summary_exploratory.csv. UTF-8, LF line ends.

Placeholder syntax, the only surface form (CLAUDE.md:19-20; fill_ledger.py PH_RE): `{{key}}`, `{{key|fmt}}`, `{{key:field}}`, `{{key:field|fmt}}`, filled by scripts\ledger\fill_ledger.py --strict. `\NUM{key}` is not used. Addressable fields: value, ci_low, ci_high, p_raw, p_holm, n_sites, n_buildings, n_events (`n_sites` holds the number of cohorts or cells, the others sub-counts; the field-name edit of 08 s.1.2 is logged in research\LOG.md by the writer seat). Quantities that are not an addressable field get their OWN key and row: the p_cert beside each Delta is the row `p_cert.<same key tail>`; the Monte Carlo SE is `mcse.<same key tail>`. The project copy of fill_ledger.py is made by the writer seat from the skill copy into scripts\ledger\ (the folder does not exist yet), with the `admitted` literal changed to `confirmatory` (08 s.1.3) and the edit logged.

Columns: key, value, ci_low, ci_high, interval_method, status, label, family_id, hypothesis_id, cohort, cell_id, design, backbone, seed, fold, aggregator, n_used, n_star_flag, unit, p_raw, p_holm, n_sites, n_buildings, n_events, source_file, run_id, estimand_version, data_year, freeze_hash, support_rule, description, rounding. `p_raw` and `p_holm` stay empty for every row (no confirmatory p-value exists).

Key naming: dot-separated, lower case, order `<quantity>.<cohort>.<design>.<backbone|all>.<cell-or-summary>.<n>`; cohort codes `deepdrid`, `brset_canon`, `brset_nikon`, `mbrset`; quantity codes `delta_p1`, `delta_p2`, `p_cert`, `mcse`, `v_p1`, `v_p2`, `pr`, `cr`, `s_t0`, `q_t0`, `offset`, `discreteness`, `infocost`, `k3_ratio`, `h3_flag`, `missed_per1000`, `extra_per1000`, `n_star`, `n_used`, `k_ref`, `n_pat`, `k5_pass`, `k1_pass`, and the nine new difference names of s.4. Examples: `delta_p1.brset_canon.d2.convnext_tiny.primary.nstar`; `s_t0.mbrset.d2.all.median`. No key contains `{ } | :`.

Status and label. `status` uses the skill's documented set (confirmatory, secondary, exploratory, post hoc, development) so that ledger_check.py needs no change. `label` carries the plan label of 07 s.5 item 16 unchanged into table headings and text: `confirmatory` (status confirmatory; text "pre-specified (confirmatory)"), `secondary` (status secondary: D4 family, P2, paired differences marked secondary in s.4), `sensitivity` (status exploratory, family F-SENS: patient-mean, one-image, gradable-only, both-camera drop where run), `exploratory` (status exploratory, family F-EXPL: everything in research\plan\EXPLORATORY.md and PREREG s.11 line 108 except D4), `descriptive` (status secondary, family F-DESC: counts, Table 1, planning table, audit tables, benefit arithmetic, baselines). D4 is `secondary`: PREREG s.11 line 108 lists "D4 estimates (secondary family)" under exploratory in the sense "not confirmatory", and the ledger keeps the label `secondary`. `development` is not used: no development number may enter the ledger (PREREG line 109).

Family ids: `F-CONF` (H1, H2, H3, K-lines), `F-SEC-D4`, `F-SEC-P2`, `F-SEC-PAIRED`, `F-SENS`, `F-EXPL`, `F-DESC`. Hypothesis ids: H1, H2, H3, K1..K8, K6b, DEC (decomposition), RISK (s.4).

freeze_hash column: one definition: the `manifest_sha256` value written in the run's run.json for the run that produced the row. Basis: the sha256 of the FREEZE_MANIFEST.md working-copy bytes (CRLF on this machine) at the start of the run, as in DEVIATIONS D-S06-1; the FILE-row hashes listed inside the manifest follow D-S06-2 (LF bytes for nine files, CRLF working-copy bytes for five) and are a separate matter. The manifest changes whenever a T0ROW or STRATACOUNTS row is appended, so the controller records in DECISIONS.md one line per run, `run_id manifest_sha256`, written before that run's first label join. A row whose freeze_hash differs from the line recorded for its run_id is inadmissible. data_year is the literal `confirmatory` for rows from declared cells after the freeze; no pilot value is admitted.

## 6. Negative-result definitions (07 s.5 item 13; extends PREREG s.10 lines 83-103)
Words are fixed here. "Equivalence" is claimed for nothing: no equivalence margin is declared and no TOST is run. Where a quantity falls below a margin the paper says "below the margin", never "equivalent".

| hypothesis or line | outcome pattern | reported as |
|---|---|---|
| H1 | every evaluable cell passes K1 (ii) on P1_exact and P2_exact | validity holds in the evaluable cells, listed with the number of cells |
| H1 | an evaluable cell has upper bound above 0.055 at its final M | reversed direction (observed validity worse than the guarantee): branch (e), no guarantee claim, lead decides |
| H1 | a cell has fewer than 5,000 certificates at M = 100,000 | inconclusive: "not evaluable for K1"; if every cell of a cohort is such, no validity statement for that cohort |
| H1 | the randomized rules or Wilson show V above 0.055 | not a K1 outcome (D-S07-2); reported with V |
| H2 | interval of Delta_P1 at n*_s with lower limit above 0 | increment resolved from zero (descriptive; it is non-negative by construction) |
| H2 | interval of Delta_P1 at n*_s whose lower limit is not above 0 | "not resolved from zero": the increment is reported with its interval, no claim of an increment |
| H2 | stratum with n*_s above floor(N_s / 2) | inconclusive at n*_s: reported at floor(N_s / 2), flagged "below n*_s", p_cert printed |
| H2 | p_cert at n*_s below 0.95 (cap binding) | the estimate is reported with p_cert; the unconditional column carries the declines |
| H3 | lower 95% limit above 10 | statement made, per cohort |
| H3 | upper 95% limit below 10 | "below the 10 per 1,000 margin": no effect at the margin; no equivalence claim |
| H3 | interval contains 10 | inconclusive: statement not made, interval reported |
| H3 | Delta_P2 below 0 (certify-always lowers referrals) | reversed direction for P2 only (t0 was more conservative than the certified threshold); secondary; read together with S_s(t0) |
| K3 | point ratio above 0.5 in both BRSET cameras and Delta_P1 at least 5 | fires: demote to a note, branch (d) |
| K3 | Delta_P1 below 5 in a camera | not computed for that camera; K3 not fired for it |
| K3 | ratio above 0.5 in one camera only | not fired; both ratios and intervals shown |
| K4 | frozen operational reading (s.10 line 91) holds in at least one cohort | decision problem exists |
| K4 | every D2 cell and stratum has a one-sided lower bound at least 0.95 | producer's-risk reading in the abstract (branch b); with Delta below 10 everywhere the frozen kill clause (branch c) |
| K5 | the frozen test K_s x floor(N_s / 2) / N_s >= 60 fails for a stratum | camera split below K5 or two cohorts plus a camera split (branch f) |
| s.4 check | replicate frequency outside 3 SE of the exact value | observed departure, both numbers shown (s.4 line 40) |
| Decomposition | OFFSET negative | unsafe t0 (shortfall); positive: slack of a safe t0 |

Branch (h) (addition, research\DEVIATIONS.md D-S07-8 as amended by D-S07-9; made before any engine run, data seen: no): K4 holds in at least one cohort, and in every cohort where K4 holds the lower 95% limit of Delta_P1 at n*_s is at or below 10 per 1,000 (this K4 qualifier defines branch (h) only; H3 itself stays as frozen in PREREG s.9, per cohort, with no K4 condition; DEVIATIONS D-S07-10). It covers a pattern that PREREG s.10 branches (a) to (g) do not: (a) needs Delta of at least 10 where the K4 reading holds, (b) needs the K4 first sentence to fail, (c) needs K4 to fail fully. It changes no estimand, rule, constant, family or kill line and triggers no kill clause. Reading: the decision problem exists and the paper reports Delta with intervals and p_cert, with no H3 statement in the cohorts where the lower limit is at or below 10. Two sub-patterns are separated by the upper limit: (h1) upper limit below 10 (increment below the margin); (h2) the interval contains 10. Overlap with (a): PREREG s.10 (a) reads Delta_P1 at least 10 (the point estimate); a cohort whose point estimate is at least 10 but whose lower limit is at or below 10 matches (a) as frozen and also (h). Rule: (a) is read first; a matching cohort counts under (a), and the abstract states in that cohort that the H3 statement is not made.

## 7. Outcome-to-title table (07 s.5 item 14; extends PREREG s.10 line 103 branch table; TITLE.md is provisional)
Rules: finding-led statement of 12 to 18 words, no question, no negation or hedge, no abbreviation other than AI (DR spelled out) (JOURNAL_EXPERT_BRIEF line 28; BAR-24); "at a new site" only while claims are per cohort (VERDICT A5). No verb in a template is causal or mechanistic (s.1) and no template frames the result as a failure; every content word names a quantity that has a ledger key, listed beside the row, and the writer seat checks each title word against that key before use (10 section 3). A template is a ceiling, not a choice: the title is picked from the row the outcome selects, never from the wish. Word counts are by hand and must be re-counted by script at P5. The provisional TITLE.md string ("... set the cost ...") uses the verb "set" and is replaced by T-a if T-a is selected; TITLE.md is not edited by this seat.

Definition of Delta in this section. "Delta" means the primary-cell point estimate of Delta_P1 at n*_s (or at floor(N_s / 2) when n*_s exceeds the cap, flagged), in the SAME cohort as the K4 reading it is paired with; the H3 lower limit is the interval of that same cell (s.9 line 81).

| row | PREREG s.10 branch and outcome pattern | title template | words | ledger keys that support the words |
|---|---|---|---|---|
| T-a | (a) all pass, K4 reading holds in a cohort and Delta is at least 10 per 1,000 in that cohort | Verifying an AI diabetic retinopathy referral threshold at a new site costs extra referrals and locally graded cases | 18 | delta_p1 (lower limit above 0), n_star |
| T-b | (b) all lower bounds at least 0.95 and Delta at least 10 (producer's-risk paper, stated in the abstract) | Verifying a safe AI diabetic retinopathy referral threshold at a new site requires locally graded referable patients | 17 | n_star, k_ref, pr |
| T-c | (c) K4 fully fails, frozen kill clause | no title: the lead and the owner decide the topic | 0 | |
| T-d | (d) K3 fires: the randomized exact rule removes more than half of the increment | Exact-rule discreteness forms over half of the extra referrals from verifying an AI diabetic retinopathy referral threshold | 17 | k3_ratio, discreteness, delta_p1 |
| T-e | (e) K1 real fails (no guarantee claim; lead decides; used only if the lead authorizes a paper) | Real cohorts give observed miss rates of the exact sensitivity rule for AI diabetic retinopathy referral thresholds | 17 | v_p1, v_p2, k1_pass |
| T-f | (f) K5 fails: two cohorts plus a camera split | the row that T-a, T-b or T-h selects, unchanged; the abstract and Table 1 carry the camera-split label; a title never states a cohort count | as the row | k5_pass |
| T-g | (g) K6b fires: headline returns to the council | no title; council decides before P5 writing | 0 | |
| T-h1 | (h1) K4 holds and the upper limit of Delta_P1 is below 10 in every cohort where K4 holds | Verifying an AI diabetic retinopathy referral threshold at a new site adds under 10 referrals per 1,000 screened | 18 | delta_p1 (upper limit) |
| T-h2 | (h2) K4 holds, the interval of Delta_P1 contains 10 in a cohort where K4 holds, and no row above is selected | the T-a template (it holds while the lower limit of delta_p1 is above 0) | 18 | delta_p1 |
| T-i | K8: fewer declared cells analysed | the row selected by the analysed cells; the abstract names the backbones and seeds analysed | as the row | |

Closure rules (RA-03):
1. Precedence when more than one row matches: T-g, then T-c, then T-e, then T-d, then T-a, T-b, T-h1, T-h2 (in that order). A fired kill line is never hidden by a positive title. T-f and T-i modify the abstract and cohort table, never the precedence: T-f keeps whichever of T-a, T-b, T-h1, T-h2 applies.
2. A pattern that matches no row (for example: no cohort has a median S_s(t0) below 0.90, so the K4 operational reading fails in the sense of branch (a), yet some D2 one-sided lower bound of S_s(t0) is below 0.95, so branch (b) and its kill clause do not apply either; PREREG s.10 leaves this open) is reported with its intervals, the lead decides the title before P5 writing, and the pattern is logged in DEVIATIONS.md as an addition (data seen: yes).
3. When cohorts differ, a row applies if at least one cohort satisfies its conditions, because H3 is per cohort and the abstract states each cohort's outcome.
4. The words "costs" and "requires" in T-a and T-b, "forms over half" in T-d, "observed miss rates" in T-e (only with the values of v_p1 and v_p2 printed beside the title's claim in the abstract) and "adds under 10" in T-h1 are allowed only while the keys in the last column support them in at least one cohort at the stated interval limit.

## 8. Exploratory register pointer (extends PREREG s.11 line 108)
research\plan\EXPLORATORY.md (X-01 to X-11, created 2026-11-25 08:14 IST from REDTEAM_ENGINE_RTs7 section C). This addendum adds to it, by reference, the rows below; the controller appends them (this seat does not edit that file):
- X-12: display of lower limits of Delta_P1 at margins 5 and 20 per 1,000 (s.3); status `exploratory`, supplementary table only; the margin rule of s.3 forbids any "at least m" statement for m other than 10.
- X-13: normal-approximation resolution formula for H3 (10 + 1.96 s and 10 + 2.8 s) as a planning note; computed only prospectively, never after P4.
- X-14: any unpaired comparison of a comparator not drawn on the same calibration draws (Wilson), labelled "marginal only" (also X-02).
Nothing else is added: s.4 paired differences use the frozen bootstrap and are secondary or descriptive, not exploratory.

## Open items and concerns
1. The 10 per 1,000 margin has no external source (s.3); the paper must call it a design choice. A programme-based margin would need a source and an erratum before P4 (data seen: no).
2. Branch (h) wording follows DEVIATIONS D-S07-9 ("in every cohort where K4 holds", lower 95% limit at or below 10), split into (h1) and (h2) by the upper limit; the overlap with (a) (point estimate at least 10, lower limit at or below 10) is settled by the rule "(a) first" in s.6. The gate-auditor should confirm.
3. scripts\ledger\fill_ledger.py does not exist yet (CLAUDE.md:19-20); the writer seat copies it from the skill folder with the admitted literal `confirmatory`.
4. The nine new bootstrap statistics of s.4 are a binding request to the engine seat before the engine hash; if only some are added the rest are "point difference, no interval" (stated in s.4).
5. Table 3 upper bounds are from whole-set committed counts; the real N_s, K_s are unknown until strata_counts.py at P4. No stratum-level number is stated here.

AI-use: Sonnet 5.5 (claude-sonnet-5-5); read the briefed project files and the red-team report, wrote one synthetic arithmetic script (scratch folder sts7\mde.py, output mde_out.txt) and revised this addendum to v0.3; files touched: research\prereg\PREREG_P3_ADDENDUM_A1.md only.

ADDENDUM STATUS: READY FOR CHECK
