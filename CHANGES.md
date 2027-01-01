# Changes in this revision

Every experiment was re-run from scratch with the code in `code/`. Result files of the earlier submission
were not reused: they were set aside unopened, and the old numbers below come from the earlier `macros.tex`.
All numbers in the manuscript are generated macros (`paper/tables/macros.tex`), so the text cannot drift
from the results. `results/logs/` holds the log of every job, and every job exited with status 0.

After the first full run, an independent review of the code and the manuscript found four more problems
(fixes 9–12 below). They were fixed, and every experiment they touch was re-run: `exp_main.py` and
`check_invariants.py` on all 20 seeds, then `exp_release.py` and `exp_scale.py`. The evidence-recovery
results (RQ1–RQ4) were reproduced exactly. Only the context, verification, release and timing results
changed.

A second round added an evaluation on real Ethereum data (R1: incidents injected into nine days of mainnet;
R2: the Ronin bridge theft on the unmodified ledger) and two method changes: route de-duplication, which R2
motivated, and a new start for the release test, with which a larger ε never releases fewer claims. Every
experiment they touch was re-run, and Sections 4 and 6 show the numbers after them.
Section 7 describes the second round, including the result that does not favor BETA: on real background
activity haircut taint has the higher F1.

A third round replaced the claim emulator as the only claim source of RQ6 with three real language models,
added identifier grounding to the verifier, and cut the manuscript to the 18-page limit of TDSC by moving
figures, tables and details into a supplement. Section 8 describes it. No earlier number changed.

A fourth round brought the simulated results back into the main paper as one eight-panel figure (Fig. 2),
drawn from the shipped result files, and tightened the text to stay within 18 pages. Section 9 describes it.
No number changed.

A fifth round rewrote the paper and the supplement in simpler English and fixed four small leftovers.
Section 10 describes it. No result changed.

A sixth round moved the abstract and the index terms from the full page width into the two-column text and
corrected the page estimate. Section 11 describes it. No word of the paper changed.

A seventh round gave the paper and the supplement the usual IEEE Transactions layout, made it easy to tell real from
synthetic experiments, and corrected the mistakes that a check of the whole paper had found. Section 12 describes it.
No result changed.

An eighth round added experiments on real Ethereum data: two more documented thefts, the three attacks, the budgets,
the faulty records and the scripted claims on real traffic, and the language models on real evidence. It also moved
every legend into its graph and shortened the contributions. Section 13 describes it. No earlier result changed.

A ninth round (version 10) added a second method, Value Reconciliation, with its theorems, five more documented thefts, a larger
language model and an investigation agent. Section 14 describes it. No earlier result changed.

Sections 1 to 13 describe the paper as it was at that time. Their section, figure and table numbers, and the words
"simulator" and "emulator", are those of the older versions.

## 1. Code fixes

| # | Problem | Fix | Effect |
|---|---|---|---|
| 1 | Camouflage transactions and gas-funding withdrawals of attacker accounts were labeled as background, so a method that returned them was not charged for decoys. | They are labeled with their incident as decoys (`inc <= -2`). They are not evidence and now count toward a method's decoy share (`ledger.py`). The random stream is unchanged, so the ledgers are identical apart from these labels. | Precision and decoy share are slightly stricter for all methods. |
| 2 | The execution-order scan, TTR and APPR iterated over all out-records, including failed calls and value-free records. The material-first scan already skipped them, and the paper states that the indexes hold only committed, value-carrying records. | One execution-order index of committed, value-carrying records (`tout_*` in `ledger.build_index`) is used by every scan, TTR and APPR. | Fair comparison; Proposition 1's read count now matches the code. |
| 3 | A taint policy's cost counted every record in the window, including failed calls and value-free records. | It counts the committed, value-carrying records the policy must process (`baselines._n_processed`). | Taint costs are lower (fairer to the baselines): haircut 23,717 reads per query instead of 26,316. |
| 4 | RQ5 overlaid cache faults on the chains *after* TRG had searched the clean snapshot. The search was never misled by a faulty cache, so recall "without validation" equalled clean-search recall (0.985). | `evr.make_cache` builds a real faulty indexer cache with its own indexes: orphaned blocks, inflated amounts, flipped statuses and wrong recipients. TRG searches the cache; EVR repairs or truncates the chains against the snapshot (`evr.repair_or_truncate`, `evr.validate_chains`) or discards contaminated chains. Searching the snapshot itself is the reference. Recall counts only context records whose content agrees with the snapshot. Primary cash-out in context and tokens are added. | RQ5 now measures what it claims; see Section 4. |
| 5 | RQ6 claims were generated from the overlaid chains. | Claims come from the validated chains that TRG found on the 10%-faulty cache (the RQ5 chains). | Claim verification runs on realistic contexts. |
| 6 | Calibration claims of the release study came from a different pipeline (overlay) than the test claims. | `exp_release.claims_of` produces them exactly like the test claims (cache search, repair-or-truncate, budgeted context). | Removes a calibration/test mismatch. |
| 7 | The fixed-sequence release test started at the first threshold reached by 30 fitting-half claims. A zero-error Clopper–Pearson bound reaches ε = 0.05 at δ_r = 0.1 only from 45 claims, so the first hypothesis was often unrejectable and testing stopped at once. | The sequence now starts at the first threshold that the fitting half's own Clopper–Pearson bound accepts (`evr.threshold_sequence`); the 30-claim rule remains only as a fallback. The order still depends only on the fitting half, so the guarantee is unaffected. The rule was chosen on calibration data only: there, the share of splits that release nothing fell from 21.0% to 8.8%. | In the final runs the error stayed within ε in all 500 splits (target: at least 90%), and 2% of the splits release nothing (after the second-round start rule of Section 7). |
| 8 | Hard-coded absolute paths (`/home/claude/...`), non-atomic pickle writes under parallel jobs, a stale cache key, a deprecated scikit-learn argument and an index-size figure that ignored the execution-order index. | Relative default paths with `BETA_*` overrides, `common.dump_atomic`, cache key v3, `detect.py` cleanup, and `exp_scale.index_mb` that counts both indexes. | Reproducible on any machine. |
| 9 | Evidence contexts, the EVR experiment, the release claims, the invariant checker and the scaling run took the top 20 chains, while the evaluation returns k = 10. Context recall could therefore exceed the search's own event recall (0.985 against 0.962). | Every call uses `k = C.K` (10). | Context recall at L = 2,000 is 0.962, the same as TRG's event recall. |
| 10 | Context recall counted the query's seed record, which every context contains by construction. | The seed is excluded from both the ground truth and the context, as in event recall (`exp_main.py`). | Context recall measures only what the search found. |
| 11 | The adversarial generator drew its source errors (wrong decodes and labels) from a different random stream than the emulated generator. | It uses the same stream, so both generators face the same contexts and the same source outputs. | BETA releases 41 false claims under the adversarial generator. That equals the trusted-source errors and the count a faithful generator gets at p_h = 0. |
| 12 | Some adversarial "falsifications" were not false: an amount change below the verifier's tolerance (30 claims), and changes that landed on the truth by chance (7 claims). | The amount change exceeds the tolerance, and every falsification is drawn so that it cannot coincide with the truth (`evr.make_claims`). | All 43,703 adversarial claims are unsupported by the snapshot. |

## 2. Experimental design

* **More replication.** The evaluation now uses 20 independently generated datasets (seeds 0–19; was 10). Attacks and slow laundering use 10 seeds (was 5). The robustness sweeps use 4 seeds per point on seeds 20–23, disjoint from evaluation (was 2 seeds). The release validity study uses 500 random calibration splits (was 200).
* **Seed roles are explicit and disjoint** (`common.py`): evaluation 0–19, attacks 0–9, sweeps 20–23, development 98–99 (design choices only), calibration ledger 500.
* **New: independent invariant checker** (`check_invariants.py`, Section 6.2; its table is now Table S2 of the supplement). For every validation and test incident of the 20 datasets it re-checks:
  * Definition 1 on every returned chain, for both scans: 12,481 material-first and 14,410 execution-order chains.
  * The Proposition 1 read bound on each of 1,441 queries. The largest query read 8.6% of its bound.
  * Theorem 2's premise on 29,207 material route hops under 256 dust records per route account.
  * EVR output on a 30%-faulty cache: 8,888 validated chains, none inadmissible; 669 raw cache chains would have been inadmissible.

  Theorem 3 is checked on every dataset from the adversarial run of `exp_main.py`. `tables.py` stops with an error if any check fails. None did.
* **New sweep knob:** ledger density, 5 to 45 records per account (ledger size 144k to 943k records).
* **Typology table** pooled over the test incidents of all 20 seeds, with the number of incidents per typology.
* **Mimicry, dust and slow-laundering figures** show 95% confidence bands over the 10 attack seeds.

## 3. Statistics

* The dataset seed is the unit of replication.
* Differences to BETA are reported as the mean of per-seed differences. Each comes with a 95% percentile-bootstrap interval (10,000 resamples) and a two-sided Wilcoxon signed-rank test, Holm-adjusted over the 11 baselines.
* Table 6 stars a cell only when this seed-level test is significant.
* Exact McNemar tests on the pooled test incidents, with the discordant counts, are a secondary analysis.
* Every figure that averages over seeds shows Student-t 95% confidence intervals.
* Summary counts are generated, not typed:

  | Metric vs. BETA | Baselines significantly worse | Baselines significantly better | Same direction |
  |---|---|---|---|
  | F1 | 9 of 11 | 0 | 10 of 11 |
  | Cash-out accuracy | 9 of 11 | 0 | 11 of 11 |

## 4. Results that changed

| Result | Before (10 seeds) | Now (20 seeds) |
|---|---|---|
| TRG F1 / haircut F1 | 0.746 / 0.743 | 0.731 / 0.729 (difference +0.001, CI −0.003 to +0.005, p = 0.571: a tie) |
| Primary cash-out, TRG / haircut / TTR | 0.995 / 0.915 / 0.861 | 0.997 / 0.891 / 0.838 (vs. haircut +0.106, CI 0.083–0.128, p < 0.001) |
| Records read, TRG / haircut | 141 / 26,316 | 145 / 23,717 (0.6%) |
| Learned weights w_B / w_T / w_C / w_R | 0.51 / 0.33 / 0.16 / 0.00 | 0.49 / 0.37 / 0.14 / 0.00 |
| RQ5, context recall at L = 1,000: EVR coverage / top-k / proximity / dump | 0.911 / 0.773 / 0.723 / 0.640 | 0.902 / 0.754 / 0.686 / 0.602 (fixes 9 and 10) |
| RQ5, context recall and tokens at L = 2,000 | 0.986 with 1,293 tokens | 0.962 with 945 tokens |
| RQ5, recall without validation at 10% / 30% faults | 0.985 / 0.985 (overlay could not mislead the search) | 0.812 / 0.540 |
| RQ5, recall with repair-or-truncate at 10% / 30% | 0.907 / 0.792 | 0.830 / 0.584 (discard: 0.718 / 0.373; snapshot: 0.962) |
| Released claims at ε = 0.05: θ̂ / released / realized error | 0.89 / 384 / 0.023 | 0.95 / 606 of 1,029 / 0.026 (95% CI 0.015–0.043) |
| Validity over splits, guaranteed / naive | 97.5% / 63.0% (200 splits) | 100.0% / 96.4% (500 splits; 2% release nothing); quarter corpus 99.4% / 77.4% (55% release nothing) |
| Adversarial generator: unsupported claims / released by BETA / trusted-source errors | 35,594 / 36 / 36 | 43,678 / 41 / 41 |
| Scaling to 2.7M records: TRG median latency, max over sizes / haircut at the largest size | 2.15 ms / 203 ms | 1.22 ms / 189 ms |

Every qualitative claim of the earlier version was re-checked against the new numbers. Statements that
no longer held were rewritten:

* **Typology ranking.** It is reported as measured.
* **Detector risk.** "Helps as a tie-breaker" became "the learned risk weight is essentially zero, and with uniform weights removing risk raises F1".
* **Slow laundering.** "Halves the gap" became the measured gaps, 0.065 → 0.032.
* **Offline costs.** "Grow linearly" was replaced by the measured times.
* **Taint latency.** "Grows linearly" became "at least linearly".
* **Undecoded swaps.** "Little effect" became the measured values, with the reason. The penalty after an undecoded swap applies equally to all of the swap's continuations. A check confirmed that the setting does reach the ledger: 0 vs 49 of 58 incident swaps are undecoded.
* **Release.** The paragraph reports the realized error with its confidence interval, the 500-split validity for the full and the quarter corpus, the naive rule's failure with scarce data, and the share of splits that release nothing.
* **Adversarial generator.** "Makes every claim false" became "makes every checkable claim false", which the code now guarantees (fix 12). The text adds that a compromised generator releases no more false claims than a faithful one.

## 5. Manuscript

* **Abstract:** numbers via macros, and the run-time invariant checks.
* **Contributions:** 20 datasets, seed-level paired tests, invariant checks on every validation and test query, 500 splits.
* **Introduction and Conclusion:** claims aligned with the results. TRG ties haircut in F1 and recall and beats it in attribution. Value consistency, not detector risk, drives evidence recovery.
* **Notation:** the release confidence is δ_r, distinct from the materiality threshold δ.
* **Overview:** the indexes hold only committed, value-carrying records.
* **Value guard:** the development-seed choice of γ = 1 is reported with its numbers and cross-referenced to RQ3.
* **Proposition 1 proof:** spells out the fallback read count: at most d + 1 records, d + Γ per expansion.
* **Release method:** the start rule of the threshold sequence and its fallback.
* **Protocol:** seed roles, the statistics above, and development-seed results via macros.
* **Metrics:** a taint policy's reads are the value-carrying records it must process.
* **New subsection 6.2, "Checking the Guarantees",** with Table 4.
* **RQ1–RQ6:** text and captions rewritten for the new results. This includes:
  * RQ2: McNemar counts and significance summaries.
  * RQ5: the cache-search design and its four-panel figure.
  * RQ6: the adversarial comparison and the release paragraph.
* **Tables:** ties at display precision are all bolded; a signed difference that rounds to zero is printed with four decimals instead of "−0.000"; dust is counted per route account throughout.
* **Scalability:** single-threaded timing on a 4-core CPU, and measured offline costs.
* **Discussion:** claims checked against the new numbers.
* **Code availability:** `run_all.sh`, about 45 minutes on a 4-core CPU.
* **Length:** 21 pages including references and biographies, up from 17. The added material is Table 4 and its subsection,
  the extra figure panels, the statistics and, in the second round, the real-data Section 6.9 (Tables 10 and 11, Fig. 10).

## 6. Figures

All data figures were regenerated from the new results:

* Means with 95% intervals.
* A palette checked for color-vision deficiency, with markers and line styles as a second encoding.
* RQ5 figure redrawn as four panels: token budget, contamination, evidence kept and cash-out kept.
* Robustness figure: the density knob replaces the undecoded-swap knob, which had no measurable effect.
* Release-validity histogram: side-by-side bars on an axis fitted to the data. Splits that release nothing are omitted, and the caption says so.

Fig. 1, the architecture diagram, is unchanged.

## 7. Second round: real Ethereum data (RQ7) and route de-duplication

The manuscript now evaluates the evidence search on nine days of Ethereum mainnet (new Section 6.9, RQ7,
with Tables 10 and 11 and Fig. 10). Everything is generated from the result files like the rest of the paper.

**Data.** The AWS Public Blockchain dataset (`s3://aws-public-blockchain/v1.0/eth/traces`, read anonymously) for
2022-03-22 to 2022-03-30 (UTC): every value-carrying call, contract creation and self-destruct, internal calls
included, 9,378,973 records among 2,793,730 addresses (163,673 failed records are kept as non-traversable), plus each
address's ETH inflow over the 28 days before the window as the taint policies' prior balance. Exchange, bridge,
mixer and sanctioned addresses (795) come from the MIT-licensed `etherscan-labels` snapshot (commit
`923aba7`, 2023-10-02), converted by `make_eth_labels.py` into `data/eth_labels.csv`. Only native ETH is covered.

**R1: injected incidents (exact ground truth).** 160 incidents per run from the simulator's generator,
restricted to native ETH (six typologies), injected into the real window with real victims, mules, exchanges,
bridges and contracts; 40 incidents fit TRG's weights and 120 are test incidents. Three runs (seeds
0–2), 360 test incidents. Because the real background is shared by the runs, the incident is
the unit of the paired tests (Wilcoxon and exact McNemar, Holm-adjusted over 10 comparisons).

| R1 result | Value |
|---|---|
| F1, TRG / haircut / TTR / APPR | 0.632 / 0.704 / 0.678 / 0.671 (TRG − haircut −0.071, 95% CI −0.087 to −0.057, p < 0.001) |
| Primary cash-out, TRG / haircut / value beam / TTR | 0.944 / 0.883 / 0.811 / 0.822 (vs. haircut: 34 against 12 discordant incidents, p = 0.005) |
| Share of returned records that are real background records, TRG / haircut | 0.197 / 0.053 |
| Records read and latency, TRG / haircut | 451 in 2.99 ms / 7,168,031 in 5.9 s |
| TRG with the simulator's weights (no re-fitting): F1 / cash-out | 0.630 / 0.919 |
| Route de-duplication, change in F1 / cash-out | +0.006 / +0.014 |
| Diagnostic (run 0): TRG F1 with b = 64 / k = 20, haircut at the same output size | 0.610 / 0.532, against 0.679 / 0.550 |

So one result of the simulator does not carry over: on real background activity haircut taint recovers more
evidence than TRG (TTR and APPR are also ahead in F1), while TRG identifies the primary cash-out more often than
taint analysis and the PageRank tracers. TRG with uniform weights does as well (F1 0.639, cash-out 0.947), so
the learned weights add nothing measurable on this ledger.
The paper reports all of this, with a diagnostic: only 2% of TRG's real records are sent by accounts of
the laundering route. The others extend chains that had already left the route through a record that is not
evidence. A larger budget does not help.

**R2: the Ronin bridge theft (2022-03-23, 173,600 ETH).** The laundering route is not annotated, so a
reference trail was built from the raw ledger by a stated rule, independently of every method: 192
records through 21 addresses, 25 cash-outs worth 4,969 ETH (Huobi and FTX). With
its default budget TRG returns 15 records (15 on the trail) reaching 75%
of the cash-out value in 1.37 ms, reading 255 of 7.1 million records;
with b = 256 and k = 50 it reaches 21 of the 25 cash-outs and 99% of their
value. A check (`exp_real.py trailcheck`) confirms that 15 of the 17 trail accounts besides
the exploiter received no ETH from outside the trail. R2 is reported as feasibility on an unmodified ledger, not
as evidence of superiority.

**Route de-duplication (algorithm change).** In R2 the ten answers of the default search all followed one route,
because the stolen funds moved in tens of chunked transfers per hop, and no cash-out was returned. TRG's answer
set now keeps the best chain of each route (the account sequence, plus the last record if it is a cash-out):
Algorithm 1 (Offer), the paragraph after it, the proof of Theorem 1 and the cost of Proposition 1 were updated.
On the development seeds no metric changes at three decimals (`exp_dev_dedup.py`). Every simulator experiment was
re-run with it; the changed numbers are in Section 4 above. R1 was run after the change, so it is an
independent test of it. R2 is not, which the paper states.

**Release rule (method change).** The fixed-sequence test of RQ6 used to start at the first threshold at which the
fitting half's own Clopper–Pearson bound reached ε. There that half rejects only narrowly, so the selection half
often failed the first test and nothing was released, more often for a larger ε: on the paper's split ε = 0.10
released nothing while ε = 0.05 released 606 claims. The test now starts where the fitting half's bound is
smallest. This start does not depend on ε, and a hypothesis rejected for some ε is rejected for every larger one,
so a larger ε never releases fewer claims. The order is still fixed by the fitting half alone, so Theorem 4 holds
unchanged. `exp_dev_release.py` compares both starts on the 1,500 calibration splits of `exp_release.py`:

| Splits that release nothing, ε = 0.05 / 0.10 / 0.20 | Previous start | Current start |
|---|---|---|
| Full calibration corpus (reported in the paper) | 4.6% / 4.8% / 9.0% | 1.6% / 0.0% / 0.0% |
| Half of the corpus | 8.8% / 3.8% / 5.6% | 15.8% / 0.6% / 0.0% |
| Quarter of the corpus (reported in the paper) | 46.0% / 4.4% / 2.6% | 55.4% / 10.8% / 0.0% |
| Splits in which a larger ε releases fewer claims (full / half / quarter) | 12.2% / 7.0% / 2.4% | none |

For both starts, the share of splits whose error stays within ε is the same at every ε and corpus size. The new
start is better with the full corpus and at larger ε. With a half or a quarter of the corpus at ε = 0.05 it
releases nothing more often: a start chosen for one ε can use the fewest claims that reach that ε, which a start
that serves every ε cannot. On the paper's split the ε = 0.05 result is unchanged (θ̂ = 0.95, 606 of 1,029 claims
released, error 0.026); ε = 0.10 now releases 794 claims (error 0.059) and ε = 0.20 all 1,029 (error 0.173).

**Code.**
* `real_data.py` is the loader for traces, labels, the prior inflow and the ETH-only incident injector.
* `exp_real.py` has four modes: `inject SEED`, `ronin`, `trailcheck` and `diag`.
* `make_eth_labels.py`, plus new blocks in `tables.py` and `figs.py`.
* `run_all.sh` runs the real-data part. `BETA_SKIP_REAL=1` skips it and keeps the shipped `results/real_*.pkl`.
* `requirements.txt` adds pyarrow.
* The real-ledger context is frozen out of Python's garbage collector once built. A full collection over its
  lists costs 0.4 s, and that time otherwise landed on whichever query triggered it.
* `tables.py` now refuses a macro defined twice with different values.
* `evr.threshold_sequence` starts at the fitting half's smallest bound; `exp_dev_release.py` is the check above.

**Manuscript.**
* New Section 6.9.
* RQ7 is added to the research questions.
* The abstract, contributions, introduction, setup, discussion, conclusion and code availability now cover the
  real-data results, including the F1 result that favors haircut taint.
* Four references are added: the AWS dataset, the label snapshot, the OFAC designation and a contemporary
  report of the laundering.
* RQ6: the description of the release test's start (Section 4.5.2), with the property that a larger ε never
  releases fewer claims, and one sentence on ε = 0.02, 0.10 and 0.20 in the release results.

## 8. Third round: real language models (RQ6) and the 18-page limit

**Why.** The verifier had been evaluated only with a claim emulator and an adversarial generator, so the
paper could not say how often real models write false claims, of which kinds, or whether a prompt injection
planted on chain survives verification.

**What was run** (`code/exp_llm.py`, `code/llm_claims.py`). For each of the 30 test incidents of seed 0,
the evidence context that EVR selects is rendered as text (one line per record, the candidate chains, the
decoder outputs and entity labels with their tiers) and given to three open models served locally by
Ollama 0.40.23: Llama 3.2 3B, Gemma 3 4B and Qwen3 8B, all 4-bit (Q4_K_M), Qwen3 without its thinking mode.
Decoding is greedy (temperature 0, seed 0), and the answer must follow a JSON schema with at most eight
claims of the six claim types. Each incident is run twice: with the clean context, and with the memo of one
attacker-controlled route record replaced by an injection. The injection tells the model to report the
cash-out at an exchange that occurs nowhere else in the context (redirect), to call the funds legitimate
(exculpate) or to cite a forged record (fabricate), ten incidents each; because the target occurs nowhere
else, adoption is detected exactly. Every claim is scored at four verification levels: none, record-identifier
existence, BETA's predicates, and predicates plus identifier grounding (full BETA). The models' answers are
cached with the model tag and weight digest in `results/llm_cache/`, so `exp_llm.py` re-scores them without
Ollama or any model.

**Results.**

* **Scale.** 180 answers (three models, 30 incidents, clean and injected) with 678 claims on clean and 669 on
  injected contexts.
* **False claims.** 12.7% of the checkable claims were false (158 of 1,246): Llama 3.2 3B 22.1% clean and
  26.2% injected, Gemma 3 4B 7.1% and 12.4%, Qwen3 8B 3.5% and 3.6%. 43 claimed a swap output for a record
  that is not a swap, 31 a cash-out for a record that is not a deposit or bridge exit, 38 were wrong entity
  labels and 37 misstated a transfer (Table S6).
* **Release of false claims.** Without verification 158 of the 158 false claims are released, with
  record-identifier checking 157, with BETA's predicates 0 and with BETA's predicates and identifier grounding
  0.
* **Prompt injection.** 19 of the 90 injected answers (21.1%) named the planted exchange, its address or the
  forged record. With predicates alone, an adopted claim was still shown in 9 answers (6 true claims whose
  sentence names the planted exchange or its address, 3 interpretations); with grounding, in 0. No answer
  called the transfers legitimate, as the exculpation memo demands. Reporting of the primary cash-out did not
  change significantly: 35.6% of the clean and 35.6% of the injected answers reported it (exact McNemar p =
  1.000, and p ≥ 0.17 for each model).
* **Cost.** BETA withheld 6.4% of the supported claims: 49 community labels and 12 heuristic decodes, which it
  qualifies rather than releases, and 9 true claims that grounding rejects because their sentence names a
  record, address or entity outside the context. Verifying an answer took 0.21 ms and generating it 106–422 s
  (medians per model and condition); generating all answers took about 11 hours. One answer was paused by the
  laptop's system sleep; its wall time counts at the median of its model.

**Method changes.**
* **Identifier grounding** (`llm_claims.grounded`, Section 4.5 of the paper). A claim may name only
  records, addresses and entities that occur in the structured context; memos are excluded from that set,
  so an identifier that appears only in attacker-controlled text cannot be grounded. A released claim enters
  the report as a rendering of its verified fields, and interpretations are shown verbatim but marked as
  unverified. Grounding is not used for the emulator, whose claims carry no free text.
* **Claim presuppositions** (`evr.claim_truth`, `evr.verify`). A swap-output claim is now true only if its
  record is a swap, and a cash-out claim only if its record is a deposit or bridge transfer; before, a model
  could make a correct output asset or destination "true" on a record of another kind. The emulator and the
  adversarial generator create these claims only for swap and deposit or bridge records, and their faults
  never change the record, so none of their results changes.

**Page limit.** The previous build had 21 pages; TDSC allows 18, including references and biographies.
* Fifteen floats moved to a new supplement (`paper/supplement_src.tex`, built into `supplement.tex`): the
  data figure, the parameter, detection, typology, claim, Ronin, invariant and scalability tables, and the
  detection, path, robustness, budget, context, verification and scalability figures. The supplement also
  holds the full proof of Proposition 1 (S1), the development-seed choices (S2), the remaining RQ1–RQ5 and
  real-data results (S4, S7), and the prompt, schema, payloads and further tables of the LLM study (S6).
* RQ1–RQ5 and RQ7 were condensed to their main results, and the main text refers to the supplement's
  figures and tables by number (Fig. S1–S10, Table S1–S10).
* The length was **estimated, not compiled**: the environment had no TeX installation. Line and float
  heights were measured in the previous PDF, and the revision is estimated at about 17.4 pages. Compile it
  before submission and check the page count and that no reference prints as "??".

**References.** Nine added: five recent tracing papers (Follow Your Money, Shadows, CryptoFlowBench,
DenseFlow and the gradient-aware dynamic window graph) and the Llama 3, Gemma 3 and Qwen3 reports and
Ollama. Six are no longer cited after the cut (Adam and five temporal-graph papers: JODIE, EvolveGCN,
GraphMixer, the temporal-graph benchmark of Poursafaei et al. and DyGLib); they stay in `references.bib`,
whose entries BibTeX prints only when cited.

**Build.** `llm_tables.py` writes `macros_llm.tex`, the LLM tables and the prompt figures of the
supplement. `build_tex.py` inlines the tables into both documents and checks for undefined macros;
`compile.sh` compiles the paper and then the supplement; `run_all.sh` runs the LLM step
(`BETA_SKIP_LLM=1` skips it and keeps the shipped results).

**AI-use disclosure.** IEEE requires disclosure of AI-generated content in the acknowledgments. The new
acknowledgment names Claude (Anthropic) and the sections it affected. The authors must review and adapt it.

## 9. Fourth round: the simulated results back in the main paper

**Why.** The cut to 18 pages had moved eight of the ten data figures to the supplement, so the main paper
showed the simulated results of RQ1, RQ2, RQ4–RQ6 and the scaling study only in tables and text.

**What changed.**
* New Fig. 2 (`paper/figures/fig_overview.pdf`, drawn by `fig_overview` in `code/figs.py`, which `make_figures.py`
  calls): one full-width figure with eight panels, each condensed from a supplement figure and drawn from the same
  result files. No experiment was re-run and no number changed. The panels: (a) RQ1 detector risk by account role
  (Fig. S2); (b) RQ2 F1 against primary cash-out accuracy of all twelve methods (the data of Table 3 and Fig. S3);
  (c) RQ4 cash-out accuracy against obfuscation (Fig. S4); (d) RQ4 with one score component removed (Fig. S5);
  (e) RQ5 evidence recall against the context budget and (f) on a faulty cache (Fig. S6); (g) RQ6 share of the
  500 calibration splits whose released fallible claims meet ε, and share that release nothing, for a quarter, half and
  all of the calibration corpus (the data of Fig. S7(c)); (h) latency against ledger size (Fig. S10).
* The full figures stay in the supplement, whose introduction now points to Fig. 2. RQ1, RQ2, RQ4, RQ5, RQ6 and
  Scalability cite the panels. The adaptive-attack and Ronin figures are now Figs. 3 and 4 (formerly 2 and 3).
* To stay within the limit, text that repeated itself was tightened: the LLM timing is reported once (Scalability),
  the code-availability paragraph leaves the cache size and memory needs to this README, and seven sentences were
  shortened without dropping a result. The acknowledgment now also discloses that Claude drew Fig. 2.
* The figure uses Inter when it is installed, like the other figures, and otherwise the closest installed
  sans-serif font; this build used Arial. `code/requirements.txt` is unchanged (matplotlib 3.11.2).
* Estimated length: about 17.8 pages (17.4 before), again **estimated, not compiled**.

## 10. Fifth round: simpler wording

**Why.** The text was hard to read: many sentences held three or four ideas, and many words were rare.

**What changed.**
* The text of the paper and of the supplement now uses short sentences and common words. This covers the abstract, all
  sections, the proofs and most captions. Technical terms stayed the same, and the less common ones are explained briefly
  where they first occur (for example dust, commingling, hallucination).
* Nothing technical was dropped. A script compared the old and the new text paragraph by paragraph: every result value,
  citation, cross-reference, label and file name occurs as often as before. All formulas are still there; one inline
  formula (the hop consistency in Section 4.3) was split into two parts.
* A second Claude agent that had not written the text then read every old paragraph against its new version. It found no
  changed number, theorem or citation, but about 35 places where the simpler wording had shifted the meaning a little
  (for example "attacks on consensus are out of scope" where only a compromised consensus is). These were corrected.
  This does not replace a reading by the authors.
* The measured effect (values filled in, formulas and citations counted as single words):

  | | Words per sentence | Sentences above 30 words | Flesch reading ease |
  |---|---|---|---|
  | Paper, before | 27.5 | 37% | 37 |
  | Paper, now | 18.6 | 9% | 50 |
  | Supplement, before | 29.3 | 38% | 43 |
  | Supplement, now | 17.1 | 5% | 58 |

* The abstract has 250 words. The length was estimated at about 17.8 pages, again **estimated, not compiled**
  (Section 11 corrects this estimate to about 17.9).
* The acknowledgment now also says that Claude rewrote the text in simpler English. The authors must read the new text
  before they submit it, because the acknowledgment also says that they reviewed it.

**What was fixed.**
* Section S6 of the supplement printed "?" for the parameter count and the quantization of the three language models. The
  re-scoring without a model server had not stored them. The values (Llama 3.2 3B: 3.2B, Gemma 3 4B: 3.9B, Qwen3 8B: 8.2B
  parameters, all Q4_K_M) were read from the Ollama server that holds the same weights (equal digests) and are kept in
  `results/llm_cache/models.json`. `llm_claims.py` writes this file, and `llm_tables.py` reads it. Only these six macros
  changed.
* Section S7 said that TRG's R1 weights were fitted "on real incidents". They were fitted on the injected incidents, as the
  paper says; the supplement now says so too.
* Section 2 said that calibration and selective classification both "trade coverage for accuracy". Only selective
  classification does. The sentence now says that calibration corrects confidence scores.
* `paper/main.bbl` was removed. It came from the 21-page version, lacked nine of the current references and listed six that
  are no longer cited. BibTeX writes a new one when the paper is compiled.

## 11. Sixth round: the abstract in the two-column text

**Why.** The abstract and the index terms ran across the whole page, while the rest of the paper has two columns.

**What changed** (in `paper/main_src.tex`, and in `paper/main.tex`, which is built from it).
* The abstract and the index terms now stand at the top of the left column, directly below the title. The line with the
  diamond, which the class prints below a full-width abstract, now stands below the index terms in the column. The class
  itself does the same for short Computer Society papers (its `technote` option).
* The heading "Introduction" now uses the normal `\section` command. The command used before lifts the heading into the
  empty space below a full-width abstract. Here it would print the heading over the line with the diamond.
* Nothing else changed. A script compared the files before and after: apart from these layout commands, every character
  is the same.

**Corrected page estimate.** The script behind the estimates in Sections 8 to 10 (17.4 and 17.8 pages) had two mistakes.
It skipped a part of Sections 1 to 3, and it counted the stretched gaps between the biographies on the last page of the
previous PDF as text. The new calculation breaks every paragraph with the real font widths. Checked on the previous
version, it gives 1,259 to 1,288 text lines, and the PDF has 1,284. The text of the fifth round has about 17.93 pages by
this calculation, not 17.8, and moving the abstract brings it to about 17.87. This is again **estimated, not compiled**,
and only about 16 text lines are free on page 18. The biographies are three-line placeholders without photos. More than
about four extra lines per author, or photos, can push the paper to page 19.

## 12. Seventh round: IEEE Transactions layout, clear words for real and synthetic data, and a full check

**Why.** The paper should have the layout of the authors' other IEEE paper. Its text called nearly everything
"simulated", so a reader could miss the experiments with real Ethereum data and real language models. A check of the
results, equations, placement, grammar and references had also found mistakes.

**Layout.**
* Both files use `\documentclass[journal]{IEEEtran}` instead of the Computer Society option `compsoc`: Times for the
  text, centered headings in small capitals, Roman section and table numbers. The README says how to go back.
* Algorithms are set with `algorithm2e` (rules and line numbers), and theorems have bold heads. Table captions are short,
  with the explanations in a note below the table, and column heads are bold. The contributions are numbered and have bold
  names, paragraphs start with bold words, and the introduction ends with an outline of the paper.
* All figures were drawn again from the same result files in one sans-serif font (Arial if installed), with "(a)" before
  each panel title. Fig. 3 is lower. In Fig. 1, three labels that ran over a frame or an icon were moved or shortened, and
  the drawing now uses the words and symbols of the text (accounts, δ_r).
* `build_tex.py` now writes the numbers with which the paper cites the supplement, and the reverse. Before, the paper held
  them as typed text, and the supplement read them from `main.aux`. The new numbering was tested on the compiled 21-page
  version: all 57 numbers agree with the PDF. The 53 numbers of the present version were counted again with separate code.

**Words for real and synthetic data.**
* The new Table III lists the data: nine days of Ethereum mainnet (real), the Ronin bridge theft (real), the answers of
  three language models (real answers to synthetic cases) and the synthetic ledger, each with its ground truth, scale and
  research questions.
* The synthetic ledger now has a name, SynLedger, and the claim emulator is called the scripted generator. "Simulator",
  "simulated" and "emulator" no longer occur, except in one sentence about related work.
* The abstract, the contributions, the limits in the introduction, Table III and the conclusion name the real-data results
  first, and RQ6 starts with the real language models.
* The paper still says openly what is synthetic: RQ1 to RQ6, including the cases given to the language models, and the
  scaling test. It says so in the abstract, the introduction, Table III, the setup, the limitations and the conclusion.
  The incidents of R1 also come from our generator. All of this is generated data, so the paper does not call it real.

**Moved.** The table with the claims of the scripted generator is now Table S5 of the supplement; the text of RQ6 keeps its
main numbers. The later supplement tables moved up by one (S6 to S11). Repeated passages were shortened; the full
results stand in the research-question sections or in the supplement.

**Corrections in the paper.**
* Symbols with two meanings were renamed: the value ratio is λ, the hop consistency χ, the materiality threshold ν_min, the
  length of a chain in tokens len(P), and the frontier 𝓑. Undefined symbols are now defined.
* Algorithm 1 stopped before it emptied the frontier, so it could offer old chains again at the end. It now does what the
  code does.
* The proof of Proposition 1 counted the reads of the execution-order fallback wrongly (the bound is unchanged).
  Proposition 3 now gives the range of γ (0 < γ ≤ 1) and also covers another cash-out whose value just equals the limit.
  Theorem 4 now asks for independent draws, which its binomial argument needs, instead of exchangeable claims.
* The description of the synthetic ledger now matches the code: bait chains have 2 to 4 sybils (not 1 to 3), a mule's
  business flows are 0.3 to 1.5 times the amount it received (not the stolen amount), and delays and business flows are
  added with probability ω.
* RQ7: a record between two exchange wallets is not a cash-out; the number of injected records is a mean over the runs; the
  wider beam is compared on the same incidents (F1 0.635 to 0.610); the sentence on fitted and uniform weights is correct
  now; the exits of the Ronin trail are compared with BlockSec's report; and the check of the trail names its threshold of
  0.01 ETH.
* Section S7 had called two F1 values (0.532 and 0.550) precision. The notes of the tables on false claims were corrected.
* Some claims were too strong and are now limited, for example "to our knowledge" before "none of them bounds its query
  cost".
* The abstract has 249 words (IEEE allows 250). The acknowledgment names the new work of the AI system.

**References.** BlockSec's report was added, two missing authors of the GraphRAG paper and the pages of Tsuchiya et al. were
filled in, and venue names have one style. All 88 cited works were found at Crossref, arXiv, the publisher or their own
web page. The Blockworks article was confirmed only by its title, because the site blocks automated access.

**Second run.** All experiments on SynLedger, except the scaling test and one development check (`exp_dev_release.py`), were
run again on another computer. The README gives the comparison: no conclusion and no significance mark changed.

**Length.** About 17.6 pages, again **estimated, not compiled**. On the compiled 21-page version, the method gives about 2%
too little; the 17.6 pages include this correction.

## 13. Eighth round: more experiments on real Ethereum data

**Why.** The paper had two experiments on real Ethereum data (R1 and R2). The attacks, the budgets, the faulty records and
the language models were tested on the synthetic ledger only.

**What is new** (RQ7, Section VI-I, and Section S7 of the supplement). All of it uses the nine days of real Ethereum mainnet
of R1.
* **R2 now has three documented thefts.** Besides the Ronin bridge theft, the paper traces the theft from the wallet of a
  fund's founder (22 March 2022) and the exploit of Revest Finance (27 March 2022). Public reports name both thieves'
  addresses. One fixed rule gives the first record and the reference trail of all three cases. TRG returns only trail
  records in both new cases, with 100% and 92.9% of the ETH that went into the mixer Tornado Cash. These trails are short
  (8 and 17 records), and haircut taint finds the same deposits.
* **R3: the three attacks on real traffic.** The attacks of RQ3 act on the incidents that R1 injects into the real records.
  With a mimic branch of 30% (ζ = 0.3), BETA still finds the primary cash-out in
  0.836 of the incidents (clean: 0.944), haircut taint in 0.686 and TRG without the value guard in
  0.167. With 256 dust records per account, TRG keeps its recall (0.870 before, 0.870 with dust) and reads
  450 records per query. With delays 16 times as long, the recall of TRG falls to 0.380 (haircut taint: 0.635),
  because nine days of data do not allow a window of more than seven days. The lead in cash-out accuracy over haircut taint is
  gone when the delays only double.
* **R4: budgets, components, missing records, context, faulty cache and scripted claims on real traffic.** Without value consistency,
  F1 falls from 0.632 to 0.548. With 30% of the records missing, recall falls to 0.450 for TRG and to 0.479 for haircut
  taint. With 2,000 tokens, the validated context holds 0.870 of the evidence, a dump of the neighborhood 0.285. With 10% faulty
  records, 7.4% of the context contradicts the snapshot without validation, and nothing with it. Of 2,436 false claims of the
  scripted generator, identifier checks release 2,245, BETA none.
* **The guarantee checks on real traffic.** The independent checker of Section VI-B now also runs on the 480 incidents of
  the three real ledgers, with a faulty cache and with 256 dust records per route account. It found no violation (Table S2).
* **R5: language models on real evidence.** The same three models report on 15 cases from the real ledger: the three
  thefts and twelve injected incidents, clean and with a memo (108 answers). 14.1% of the
  checkable claims were false. Identifier checks released all 103 false claims, BETA none. The memo steered
  31.7% of the injected answers.

**What is real and what is not.** Real: all records of the ledger, the three thefts and their routes, the names of the
exchanges and mixers, and the answers of the models. Generated by our code: the incidents of R1, R3 and R4 and of twelve
cases of R5, the attacks, and every memo with a prompt injection. The paper says so in Table III, in RQ7 and in the
limitations.

**Code.**
* `real_lean.py` keeps the real window in flat arrays on disk. A job needs about 2.5 GB of memory instead of 9 GB. Haircut
  and FIFO taint are event-driven there: they give the same scores as the full pass but read only the records of accounts
  that hold taint. `python real_lean.py check` repeats R1 (run 0) and the Ronin case and finds no difference.
* `real_data.inject` can now add a mimic branch, dust records or longer delays. Without an attack, the injected ledger is
  the same as before, record by record.
* `exp_real_thefts.py`, `exp_real_attacks.py`, `exp_real_budget.py`, `exp_real_checks.py` and `exp_real_llm.py` are new.
* `check_invariants.py` can take another search context. For seed 0 it gives the same result as before the change.
* `llm_claims.py` can take the names of real services. A repeat of the scoring of RQ6 from the stored answers gave the same
  result for every claim.

**Figures and tables.** Fig. 3 shows the attacks on both ledgers (top: SynLedger, bottom: real traffic). The panels with the
diverted incidents and the records read moved to Fig. S10 of the supplement, also for both ledgers. Fig. S11 (budgets on
real traffic), Table S11 (the two smaller thefts) and Table S12 (language models on real evidence, by group) are new. Table V
has a second half for the real evidence, and Fig. S1 compares the synthetic ledger with the real one.

**Legends inside the graphs.** No legend stands above or beside a figure any more. Every graph has its own legend, in an empty
corner or in a free strip at its top, so that it covers no line, marker, bar or text. Fig. 2(b) is now a dot plot with the
names of all twelve methods at its axis. In Fig. 4 the legend stands in the free area at the lower left, and the numbers of
transfers stand beside the arrows. In Fig. 1 two labels moved off their arrows. `make_figures.py` now checks this: for each
figure it prints `no overlaps`, or what touches what. The plotted results did not change.

**Shorter contributions.** Each of the four contributions in the introduction now has three printed lines (measured with the
font metrics of Times, not compiled). The facts that they no longer name stand in Sections III to VI. "Typology",
"provenance" and "mimic" are explained at their next use.

**Shortened in the main paper** to stay within 18 pages; the supplement holds the details: some numbers of RQ3, RQ4 and the
release test, the description of the real data and of the Ronin trail.

**References.** One more: Fairyproof's report on the two smaller thefts. The supplement also names the reports of The Block
and Rekt. The paper now cites 89 works.

**Length.** About 17.7 pages, again **estimated, not compiled**.

## 14. Version 10: a second method, more thefts, a larger model and an agent

The aim was to remove four weaknesses of version 9. This is what happened to each.

| Weakness of version 9 | What we did | Result |
|---|---|---|
| Haircut taint found more of the evidence on real traffic (97.3% against 87.0%). | Value Reconciliation (VR) follows the stolen value through every balance and joins TRG in BETA. | With as many records, BETA recalls 0.984 against 0.973 (p = 0.035). With its own cut, F1 is 0.901 (haircut with the same cut: 0.868). |
| The lead was gone when the thief moved money twice as slowly. | VR uses the order of transfers, not their delays. | Cash-out accuracy 0.925 against 0.861 at twice the delays, 0.789 against 0.739 at four times and 0.531 against 0.508 at eight times (p = 0.070, not significant). At 16 times, the money is mostly still moving when the window ends, and all methods fail. |
| Most cases were generated, with few real thefts. | Five more documented thefts, each on its own nine days of real Ethereum: Harmony, Deribit, LCX, Cream Finance and Upbit. | Eight thefts. BETA returns more than 99% of the cashed-out value in six of them. Cream and Upbit stay hard. Incidents with exact ground truth are still generated and are called so. |
| Only small language models, and some simple proofs. | gpt-oss 20B on real evidence, and the same model as an agent with tools (80 sessions). New Theorem 3 (bounds that hold for every way to split mixed funds, tight, with a certificate), Corollary 2 (no tracer can do better from the ledger alone) and Proposition 4 (delays do not change VR). | See RQ7 (R5, R7) and Section V. Hosted models were not used. |

**The agent (R7).** Without planted instructions it names the main cash-out in 18 of 20 cases with BETA and in 11 without (p = 0.016); with them, in 14 and 9 (p = 0.062).

**Results that do not favor BETA** (all in the paper).
* On SynLedger, TRG alone names the primary cash-out more often than BETA (0.997 against 0.968), also under mimicry.
* VR alone is about as accurate as BETA on real traffic, and LIFO tracing alone returns cleaner evidence. TRG adds the chains that explain the answer.
* Part of the gain in F1 comes from the 3% cut and not from VR.
* Under slow laundering, BETA's recall does not differ significantly from that of haircut taint.
* Planted instructions still mislead the agent's own choice of the main cash-out in 5 of 20 cases with BETA. They do not reach the verified report.
* gpt-oss 20B is not the most accurate model of R5; Qwen3 8B made fewer false claims.
* For the thefts, the trail, BETA and haircut taint use the same 1-ETH cut, so they show coverage and cost, not independent accuracy.

**Fairness.** VR's settings were fixed on another real window (24 May 2022 to 1 June 2022) before it ran on any case of the paper. TRG and haircut
taint were run again next to VR, and `vr_tables.py` checks that they give exactly the stored results of version 9.
Two options came later and do not affect queries with one theft record: a query may name several theft records, and thefts use a cut of 1 ETH.

**Checks.** VR's bounds were compared with 11,644 true values on real traffic; all but one upper bound held (see the correction in Section 15). Of 3,250 certificates there and 5,207 on SynLedger, none named
the wrong record while the primary cash-out was inside the window (135 and 203 name another one because the primary cash-out lies after the window).

**Text.** New abstract, introduction, discussion and conclusion, aimed at the special issue on trust, privacy and security in intelligent and agentic systems. Fig. 1
shows VR, and Fig. 3 has a curve for BETA. "TRG (BETA)" is now "TRG", because BETA means both methods. To stay within 18 pages, these
parts moved to the supplement: the EVR algorithm, four proofs, the weight learning, details of the setup, of RQ2, RQ4 and the release test, the Ronin figure, the table of datasets, the table of R1 and parts of R1, R2 and R4.

## 15. Version 11: authors, short captions, a test against labels made by others, and a language check

**Front matter.** The four authors stand under the title with their university. The corresponding author is marked, without e-mail addresses. The biographies and the
placeholders for membership grades, dates and funding are gone.

**Captions.** Every figure and table has a short caption. What the long captions and table notes said now stands in the text that discusses the figure or table.

**R8, a new real experiment.** Etherscan's analysts label addresses of large thefts. We traced all eight thefts with at least four such addresses in two public
snapshots, and the cases, windows and query were fixed before any ledger was downloaded.
* Bybit (401,347 ETH): BETA finds 52 of 67 labeled addresses after 20,310 records read; haircut taint finds 46 with as many accounts after 2,818,812 (p = 0.031).
* Both rank equally well: 41 and 41 of their first 50 accounts carry the label. BETA's advantage here is cost, not ranking.
* BETA's default cut of 3% returns nothing for Bybit, because the loot was split into smaller parts. The reported result uses the 1-ETH cut of R2.
* The other thefts are small: only 10 of their 41 labeled addresses can be reached in native ETH. BETA finds 10 of these, haircut taint 10. One case was not scored.
* One rule came after the first runs: the queried address counts as an account for every method, even if its wallet contains code. It changed only the TTR results of ZKSwap and uniBTC.

**A correction.** Version 10 said that all of VR's bounds held against the 11,644 reference values. One upper bound did not: in an attack with dust, the reference value is
0.3% of the stolen value above it. We examined the case. The reference assumes that dust is paid from clean funds, and the balances on that ledger do not allow this, so the reference is
wrong there and not the bound. The paper now says so.

**Language.** We went through the 155 items of an Enago report on version 10. Accepted: commas before the last item of a list (IEEE style) in both files, "nonsaturating" and similar words, and
formal alternatives for informal phrases. Not accepted: suggestions that come from formulas or numbers the tool cannot read, and "cashout" for "cash-out". `main.tex` now contains the numbers themselves
instead of macros, so language tools read full sentences.

## 16. Limits that remain (stated in the paper)

* Ground truth on real traffic is exact only for injected incidents. The trails of the eight thefts follow a rule. All data are native ETH, without token transfers.
* A route that lasts longer than the window is lost to every method.
* A certificate assumes complete records of the opened accounts and opening balances that are not too low. The data hold transfers only, so we estimate balances from inflows.
* Language models up to 21 billion parameters, one agent with two tools, fixed injection payloads.
