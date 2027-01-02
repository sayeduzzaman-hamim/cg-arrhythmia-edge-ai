# V3 Independent Scientific Audit (repository-level)

Independent reviewer (role “Claude 3”) · 29 December 2026
Audited commit: `ab0ef6501cacd1473999f4e38d50d97bed5a7b62` (branch `main`), তোমার upload করা bundle থেকে।

## 0. Verdict

| Question | Answer |
|---|---|
| Research question defensible? | হ্যাঁ, narrow scope-এ |
| D0.7 কি PREREG_V3 লেখার ভিত্তি হিসেবে যথেষ্ট? | আংশিক। AUD-02 থেকে AUD-06 আগে মেটাও |
| INCART inference-ready? | **না।** PREREG_V3 নেই, V3 model code নেই |
| V2 pipeline | যা পরীক্ষা করেছি তাতে split ও freeze discipline মোটামুটি শক্ত; DS2 আগে দেখা, যা নিজেই disclosed |
| Root README | **বর্তমান রূপে defensible নয়** (AUD-01, AUD-08) |

সবচেয়ে আগে: (১) README সংশোধন বা “legacy” চিহ্নিত করা, (২) D0.7-এর rule-এর ফাঁক ও DS1-Val দ্বন্দ্ব মেটানো, (৩) D0.1–D0.6 repository-তে রাখা।

## 1. Scope ও evidence label

- **[CODE]** source বা notebook থেকে verified
- **[DOC]** repository document বা committed output থেকে verified
- **[EXT]** repository-র বাইরের source
- **[UNVERIFIED]** concern, প্রমাণ হয়নি
- **[REC]** recommendation
- **[LEAD]** Main Research Lead-এর সিদ্ধান্ত দরকার

পড়া হয়েছে: `v3/decision_log.md`, `v3/execution_log.md`, `v2/PREREG_V2.md`, `v2/REPORT_V2.md`, `v2/common.py`, `v2/v2_01_dataset_recordwise_split.ipynb`, INCART metadata summary, Git history।

আংশিক (targeted search বা নির্বাচিত অংশ): root notebook 02–06, 08, 09; `v2/calibrate_and_eval.py`, `train_ablation.py`, `benchmark_cpu_proxy.py`; `v2_00`, `v2_02`; V3 inspection script।

পড়া হয়নি: notebook 01, 07; `report_tables.py`, `breakdown_seed2024.py`; V3 guard/AST check script-এর বিস্তারিত; `.pt` file-এর content।

Model চালানো, training বা INCART inference হয়নি। Committed hash ও DS2 logit থেকে শুধু arithmetic check করা হয়েছে। Bundle-এর local copy-তে কিছু বদলাইনি বা commit করিনি।

Notebook line number-এর রূপ `cN:Lm`: cell index (0 থেকে) ও cell-এর ভিতরের line।

## 2. আমার আগের provisional report-এর সংশোধন

| আগের ID | আগের দাবি | Code দেখার পর |
|---|---|---|
| SCI-015 (CRITICAL) | `L,e,a,J,E` বাদ পড়তে পারে | **প্রত্যাহার।** V2 mapping পূর্ণ। INCART-এ এই symbol গুলো নেই |
| SCI-005 (CRITICAL) | `local_rr`/`rr_ratio`-তে future থাকতে পারে | **V2 formula-তে নেই। V1-এ আছে** (AUD-01) |
| SCI-009 | H2 estimand ambiguous | **প্রত্যাহার।** D0.7 L20-এ স্পষ্ট |
| SCI-012, 013 | Nesting, pairing, α অজানা | D0.7 L21–24-এ specified; code এখনো নেই |
| SCI-011 | DS1-Val beat-level split হতে পারে | V2-তে record-wise; V1-এ beat-level |
| SCI-020 | Waiting time উল্লেখ নেই | V2 documents-এ আছে; README-তে নেই |

## 3. Issue register

| ID | Severity | Evidence | Finding | আগে মেটাতে হবে |
|---|---|---|---|---|
| AUD-01 | CRITICAL | CODE | V1 `local_rr` পরের beat ব্যবহার করে; README headline এর উপর | যেকোনো public claim |
| AUD-02 | HIGH | DOC | D0.1–D0.6, PREREG_V3, V3 model code নেই | Preregistration |
| AUD-03 | HIGH | DOC | H1/H2 outcome rule অসম্পূর্ণ | Preregistration |
| AUD-04 | HIGH | DOC | ECE ও bootstrap metric-এর সংজ্ঞা নেই | Preregistration |
| AUD-05 | HIGH | DOC | DS1-Val-এর ভূমিকা নিয়ে D0.7 নিজের সাথে দ্বন্দ্বে | Training |
| AUD-06 | HIGH | EXT + DOC | Code C matching boundary documentation-এর সাথে মেলে না | Code C |
| AUD-07 | HIGH | DOC | INCART alignment check ও preprocessing অসংজ্ঞায়িত | Inference |
| AUD-08 | HIGH | CODE | README-র split, selection, metric, calibration, latency claim | Publication |
| AUD-09 | HIGH | CODE, DOC | F ও S কয়েকটি record-এ কেন্দ্রীভূত | Preregistration |
| AUD-10 | HIGH | EXT | Novelty overlap | Preregistration |
| AUD-11 | MEDIUM | CODE | Waveform ও filter future signal ব্যবহার করে | Wording |
| AUD-12 | MEDIUM | CODE + EXT | Record 201 train-এ, 202 test-এ | Publication |
| AUD-13 | MEDIUM | CODE | Excluded symbol RR sequence থেকেও বাদ পড়ে | V3 code |
| AUD-14 | MEDIUM | DOC | Log-এর অসঙ্গতি ও missing entry | Preregistration |
| AUD-15 | MEDIUM | CODE | Edge benchmark V3 question-এর অংশ নয় | Publication |
| AUD-16 | LOW | DOC | D0.7-এ training mapping পুরো লেখা নেই | Preregistration |
| AUD-17 | LOW | CODE | Reproducibility-র কিছু ফাঁক | Publication |

## 4. Findings

### AUD-01 · V1 feature-এ multi-beat lookahead · CRITICAL · [CODE]

**Evidence:** `04_dual_branch_resnet_rr.ipynb` c1:L70–72 (last change `20f4c1c`):

- window `rr_all[i-5 : i+5]`, যেখানে `rr_all[i]` হলো বর্তমান beat-এর `post_rr`।
- তাই `local_rr` পরের ৫টি interval পর্যন্ত দেখে, আর `rr_ratio`-ও সেটা বহন করে।
- L66–67-এ boundary beat-এ fallback value বসানো হয়।

**Why it matters:** README-র “S recall 3.97% → 73.82%” (L21, L34) এই feature দিয়ে পাওয়া। Step 6-এর “Best Balanced” ও edge model একই pipeline-এর উত্তরসূরি।

**Consequence:** এগুলোকে next-beat-only বা real-time ফলাফল হিসেবে দেখানো যাবে না। লাভের কতটা future context থেকে, জানা নেই।

**V2/V3:** V2 formula আলাদা ও পরিষ্কার (`v2_01` c1:L78–82): `local_rr` হলো বর্তমান `pre_rr` পর্যন্ত শেষ ১০টি interval-এর গড়, `rr_ratio = pre_rr/(local_rr+1e-6)`। এতে `post_rr` বাদ দিলে RR input-এ পরের beat থাকে না।

**[REC]** README-তে V1-কে legacy বলো এবং lookahead লেখো। V3 অবশ্যই V2-র formula ব্যবহার করুক, unit test সহ।

### AUD-02 · Preregistration-এর ভিত্তি অনুপস্থিত · HIGH · [DOC]

**Evidence:**

- `v3/decision_log.md` L5–6: D0.1–D0.6 “Locked in STEP-0. Not repeated here”, কিন্তু সেই text আমি repository-র text file-গুলোতে পাইনি।
- কোনো PREREG_V3 নেই।
- INCART loader, resampling, FULL/NOLOOK model, bootstrap, ECE বা code C-র implementation নেই।

**Why it matters:** D0.7 চারটি পুরনো decision amend করে। মূল text ছাড়া বোঝা যায় না কোন config (A–E), loss, ১০টি seed-এর list বা checkpoint rule প্রযোজ্য। “Same training protocol” (L13) যাচাই করা যায় না। V2-তে seed ৫টি (`common.py` L45), RR dimension ৪-এ fixed (L43), তাই NOLOOK-এর জন্য নতুন code লাগবে।

**[REC]** D0.1–D0.6 commit করো, তারপর একটি স্বয়ংসম্পূর্ণ PREREG_V3। H1/H2 code বাস্তবায়ন সম্পর্কে এই audit কিছু বলতে পারে না।

### AUD-03 · Decision rule-এর ফাঁক · HIGH · [DOC]

`decision_log.md` L26–30:

1. **H1:** তিনটি rule আছে: (a) 0 বাদ ও `diff1 >= 0.02`; (b) 0 বাদ ও `|diff1| < 0.02`; (c) 0 অন্তর্ভুক্ত। **0 বাদ ও `diff1 <= -0.02` হলে কোনো rule নেই**, যদিও L29 two-sided বলে।
2. **Threshold শুধু point estimate-এ।** CI `[0.001, 0.05]` ও mean `0.021` হলে “cost established at or above threshold” বলা হবে, অথচ আসল effect 0.001-ও হতে পারে।
3. **H2:** শুধু success সংজ্ঞায়িত। “upper < 0 কিন্তু mean > −0.01”, “0 অন্তর্ভুক্ত”, “lower > 0” অসংজ্ঞায়িত।

**Consequence:** result দেখার পর ব্যাখ্যা বেছে নেওয়ার সুযোগ থাকে।

**[LEAD]** Negative case যোগ হবে? “At or above threshold”-এর জন্য CI bound ≥ 0.02 লাগবে, নাকি wording দুর্বল হবে (“point estimate above threshold”)? H2-র বাকি outcome কী?

### AUD-04 · Endpoint computation অসংজ্ঞায়িত · HIGH · [DOC]

D0.7-এ নেই:

- ECE-র bin সংখ্যা ও binning পদ্ধতি, top-label নাকি classwise
- Q beat ও predicted Q কীভাবে ধরা হবে (model-এ ৫টি output)
- bootstrap replicate-এ কোনো class-এর support শূন্য হলে কী হবে
- patient ID mapping কোন file থেকে আসবে

`PREREG_V2.md` §4-এ macro-F1-এর একটি সংজ্ঞা আছে, কিন্তু D0.7 সেটা উল্লেখ করে না।

INCART-এর raw comment থেকে **৭৫ record ও ৩২ patient** মিলিয়ে দেখেছি।

**[REC]** Formula ও edge case PREREG_V3-তে লেখো; synthetic data দিয়ে bootstrap ও ECE code test করো। NLL, Brier, per-class Se/+P/support secondary রাখো।

### AUD-05 · DS1-Val-এর ভূমিকা · HIGH · [DOC]

L20: temperature “fitted per seed on DS1-Val only”। L65: DS1-Val “used only for code smoke tests and the detector gate”। দুটো একসাথে সত্য হতে পারে না। Checkpoint selection কোন data-য় হবে, D0.7-এ নেই (V2-তে DS1-Val, `train_ablation.py` L197)।

**[LEAD]** DS1-Val-এর সব ব্যবহার তালিকা করো। L65-এর উদ্দেশ্য যদি শুধু power-based go/no-go বাদ দেওয়া হয়, বাক্যটা সেভাবে লেখো।

### AUD-06 · Code C matching boundary · HIGH · [EXT + DOC]

D0.7 L42: `window_width = 54`, inclusive (`|difference| <= 54`), docstring-এর ভিত্তিতে।

কিন্তু wfdb-python **4.1.0**-র [source](https://physionet.org/content/wfdb-python/4.1.0/wfdb/processing/evaluate.py)-এ `Comparitor.compare` match করে `smallest_samp_diff < self.window_width` দিয়ে, অর্থাৎ strict। সেখানে 54 দিলে সর্বোচ্চ 53 sample match হবে, যদিও docstring “maximum permitted” বলে।

**সীমা:** তোমার pinned version 7.0.0। সেই source আমি দেখিনি।

**One-to-one (L43):** 4.1.0-এর loop sequential, contested detection-এর জন্য আলাদা branch আছে। Docstring পড়ে নয়, test দিয়ে নিশ্চিত করো।

**[REC]** Local 7.0.0-তে synthetic pair (difference 53, 54, 55; দুই reference-এর মাঝে এক detection) দিয়ে test করো। Reference list থেকে `+`-এর মতো non-beat আগে বাদ দিতে হবে, এটাও লেখো।

### AUD-07 · INCART signal path · HIGH · [DOC]

- L59: resampling 257→360 ও index scaling বলা আছে; method নেই।
- L60: “A logged R-peak alignment check runs before any model”, কিন্তু কী মাপা হবে, pass/fail threshold, fail হলে কী হবে, কিছু নেই।
- INCART-এর bandpass filter ও per-beat normalization D0.7-এ লেখা নেই।
- [EXT] INCART beat location automatic ও manually corrected নয় ([PhysioNet](https://archive.physionet.org/pn3/incartdb))।

**Why:** MIT-BIH-এ train করা model-এর window shift হলে H1 ও ECE দুটোই প্রভাবিত হতে পারে।

**[REC]** V2-র filter ও z-score হুবহু ব্যবহার করবে কি না লেখো। Alignment criterion label বা model output না দেখে আগে ঠিক করো।

Verified: Lead II সব record-এ channel index 1, fs 257 (`incart_metadata_summary.json`)।

### AUD-08 · Root README-র claim · HIGH · [CODE]

| Claim | যা পাওয়া গেছে |
|---|---|
| “strict” inter-patient, unseen patient (L3) | V1 train/validation **beat-level** stratified split (`04…` c2:L30–31), একই record দুই দিকে |
| DS2 unseen test (L16) | L10: Step 5 বাদ হয়েছে DS2 regression দেখে; “Best Balanced” DS2 ফল থেকে। DS2 model selection-এ ব্যবহৃত |
| “Macro F1 0.4354” | Notebook 06-এর output-এ এটা **5-class** average, Q-এর F1 = 0 সহ |
| Temperature calibration | `06…` output: `T = 1.0000`। Temperature কার্যত কিছু বদলায়নি; যা বদলেছে তা bias |
| “>300× faster than real-time” (L37) | `09…` c1:L104–114: random input, loop mean, thread setting নেই; শুধু forward pass |
| 1.846 ms, 139,493 params | V2 এগুলোকে legacy বলে (`PREREG_V2.md` L145); README V2/V3 উল্লেখই করে না |

`T = 1`-এর সম্ভাব্য কারণ **[UNVERIFIED]**: `06…` c1:L115–120-এ float32 loss-এর উপর finite-difference optimizer, ফলে gradient শূন্য দেখতে পারে।

**[REC]** README-কে V2-র সংখ্যা ও limitation দিয়ে নতুন করে লেখো; V1 table আলাদা “legacy” অংশে রাখো।

### AUD-09 · Rare class concentration · HIGH · [CODE, DOC]

`v2_00` output থেকে:

- DS1-Train-এর F: **380-এর মধ্যে 372টি record 208-এ** (98%)।
- DS1-Val-এর S: 213-এর মধ্যে 167টি record 220 ও 223-এ।
- DS2-র S: 1,836-এর মধ্যে 1,381টি record 232-এ (75%)।

V2 uncalibrated D: F F1 `0.0275` (`REPORT_V2.md` L133)। 4-class macro-F1-এ F-এর weight ২৫%, অথচ F প্রায় এক patient থেকে শেখা হয়।

**[REC]** Per-patient support ও per-class ফল দেখাও। N/S/V macro-F1 pre-specified secondary রাখো। **[LEAD]** Primary 4-class-ই থাকবে?

### AUD-10 · Novelty · HIGH · [EXT]

এই session-এর আগের web search থেকে; এবার নতুন করে fetch করিনি।

- De Chazal 2004 pre/post-RR ব্যবহার করেছে ([doi](https://doi.org/10.1109/TBME.2004.827359))।
- DS1→INCART zero-shot, RR, patient bootstrap প্রকাশিত ([AGENet](https://doi.org/10.3390/signals0004761529))।
- DS1/DS2-তে RR feature-এর increment মাপা preprint আছে ([Alforja & Aban](https://doi.org/10.64898/2026.10.04.26364683), peer-reviewed নয়)।

সম্ভাব্য contribution: **isolated, preregistered next-beat RR ablation, patient-level uncertainty ও calibration সহ।** Systematic search এখনো দরকার। V2 নিজে `post_rr` আলাদা করে ablate করেনি, তাই V2 থেকে effect size অনুমান করা যায় না।

### AUD-11 · Causality · MEDIUM · [CODE]

Window `[r−128, r+128)` (`v2_01` c1:L85), record-wide `filtfilt` (L36)। দ্রুত beat-এ পরের QRS window-তে থাকতে পারে। D0.7 L16 স্বীকার করে model fully causal নয়।

**[REC]** “NOLOOK” নামের বদলে `NoPostRR`। “offline, annotation-based” লেখো। `post_rr` ছোট beat-গুলোর আলাদা sensitivity analysis preregister করতে পারো।

### AUD-12 · Record 201/202 · MEDIUM · [CODE + EXT]

`v2/DATA_ENV_LOCK.json`: 201 train-এ, 202 test-এ। দুটি একই subject-এর (MIT-BIH documentation-ভিত্তিক; [AGENet](https://doi.org/10.3390/signals0004761529) এ কারণে 201 বাদ দেয়)। তাই `v2_01` c1:L155-এর “0 PATIENT OVERLAP” ভুল; record overlap শূন্য, সেটা ঠিক।

**[REC]** “Record-wise” বলো। V3 training-এ 201 রাখবে কি না **[LEAD]**।

### AUD-13 · Excluded symbol ও RR · MEDIUM · [CODE]

`v2_01` c1:L57: mapping-এ না থাকা symbol beat list থেকেই বাদ, তারপর RR হিসাব হয়। বাদ পড়া কোনো symbol আসলে beat বা flutter wave হলে পাশের interval লম্বা হয়ে যায়।

V3-তে INCART-এর `n` (32টি) একইভাবে বাদ দিলে আশেপাশের RR বিকৃত হবে। MIT-BIH-এ প্রভাবের আকার **[UNVERIFIED]**।

**[REC]** `n` classification থেকে বাদ দাও, কিন্তু RR sequence-এ রাখো; `+` রেখো না।

### AUD-14 · Log integrity · MEDIUM · [DOC]

- `execution_log.md` L160: entry 19 এখনো “PROPOSED”, date ফাঁকা; `decision_log.md` L9 ও L56 বলে accepted।
- Commit `ab0ef65`-এর message “entry 20” বলে; সেই commit শুধু decision log বদলায়, entry 20 নেই।
- L118 “see entry 15” বলে; entry 14, 15 নেই।
- L13–16: gate line ছাড়া download হয়েছিল (নিজেই disclosed)।

**[REC]** নতুন dated entry দিয়ে সংশোধন করো, পুরনো text মুছো না।

### AUD-15 · Edge AI contribution · MEDIUM · [CODE, DOC]

V2 benchmark: laptop CPU, forward-only, FP32 median 0.552 ms; INT8 ধীর (0.628 ms) ও মাত্র 3.4% ছোট (`REPORT_V2.md` L181–197)। Filtering, R detection, next-beat wait বাদ; report নিজেই তা বলে।

D0.7-এ latency endpoint নেই। দুটো আলাদা contribution।

**[REC]** যুক্ত করলে accuracy বনাম decision delay হিসেবে: FULL পরের beat-এর অপেক্ষা করে; NoPostRR window-র জন্য প্রায় 0.36 s। `filtfilt` থাকায় কোনোটাই এই রূপে streaming pipeline নয়।

### AUD-16 · Training label mapping · LOW · [DOC]

D0.7 L53-এর তালিকা (`N,R,j,B`; `A,S`; `V`; `F`) INCART-এর symbol-এর জন্য সম্পূর্ণ: count-এর যোগফল 175,919 মেলে। Entry 17 (L130) V2 mapping ব্যবহারের কথা বলে, কিন্তু D0.7 MIT-BIH training mapping পুনরায় লেখে না।

**[REC]** দুই dataset-এর জন্য একটি পূর্ণ table (`N,L,R,e,j,B` / `A,a,J,S` / `V,E` / `F` / `/,f,Q`)।

### AUD-17 · Reproducibility · LOW · [CODE]

যা মিলেছে:

- `v2/results/SHA256SUMS.txt`-এর **47/47** file (৯টি সরাসরি, ৩৮টি CRLF line ending ধরে)।
- `DATA_ENV_LOCK.json` ও locked `PREREG_V2.md`-এর hash (CRLF ধরে); locked text-এর কোনো line মুছে ফেলা হয়নি।
- Committed logit থেকে D-এর macro-F1 **0.6234 ± 0.0228**, S recall **0.5527** report-এর সাথে মেলে।

ফাঁক: dataset `.npz` repository-তে নেই (hash যাচাই হয়নি); A, B, C-র DS2 logit নেই, তাই H1 logit থেকে পুনর্গণনা করিনি; Colab-এ wfdb version pin হয়নি; hash line ending-এর উপর নির্ভরশীল।

**[REC]** `.gitattributes` দিয়ে line ending স্থির করো, বা hash-এর নিয়ম লিখে রাখো।

## 5. V2-তে যা যাচাইয়ে টিকেছে

- Train/validation/test record-disjoint (`common.py` L155–157)।
- RR scaler শুধু DS1-Train থেকে (L159–164)।
- Temperature ও bias DS1-Val থেকে, DS2-র আগে frozen (`calibrate_and_eval.py`, `PREREG_V2` CHANGELOG 18; আংশিক code review)।
- DS2 prior exposure শুরুতেই disclosed (`PREREG_V2.md` L5–14)।

V2-র H1 sign-consistency rule, significance test নয়; report নিজেই তা লেখে (`REPORT_V2.md` L98)।

## 6. Main Research Lead-এর সিদ্ধান্ত

1. H1-এর negative case ও threshold wording (AUD-03)।
2. H2-র non-success outcome।
3. ECE, Q ও zero-support rule (AUD-04)।
4. DS1-Val-এর ব্যবহার ও checkpoint rule (AUD-05)।
5. FULL/NOLOOK-এর base config, loss, ১০টি seed।
6. Record 201 রাখা হবে?
7. Alignment check-এর pass criterion।
8. README কবে ও কীভাবে সংশোধন হবে।

## 7. প্রস্তাবিত ক্রম [REC]

1. README-তে legacy warning।
2. D0.1–D0.6 commit; log সংশোধন।
3. AUD-03, 04, 05 মীমাংসা করে PREREG_V3।
4. V3 code ও unit test (RR formula, mapping, resampling, bootstrap, ECE, matching)।
5. আরেক দফা code audit।
6. Commit ও OSF timestamp-এর পরে INCART inference।
