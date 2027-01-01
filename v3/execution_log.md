# STEP-1A execution log

Purpose: a dated, factual record of what was run, what was seen, and what was decided.
Rule: each entry is written when its step is done. Outputs are referenced by file name.

## Environment
- Machine: Windows 11, PyCharm project at E:\cg-arrhythmia-edge-ai
- Python environment: .venv
- wfdb version: 7.0.0 (full list in v3/env_stage1a.txt)

## Gate status
- G0 (STEP-0): locked before this log.
- STEP-1A: no formal "ACCEPTED: STEP-1A" line was written before the download.
  Process deviation, recorded as it happened: the download ran before the gate line.
- Decisions D1.2 to D1.4 are proposals reviewed by the audit (Claude).
  The user chose to proceed without a formal ACCEPTED line.

## Decision D1.4 (fromfile flag, reviewed exception)
- Reason: v3/wfdb_source_check.txt flags "fromfile". The status stays UNVERIFIED by design.
- Evidence:
  - fromfile is called in wfdb/io/annotation.py.
  - The two enclosing functions are load_byte_pairs (line 2656) and _load_archive_byte_pairs (line 2699).
  - Both read annotation files (extension "atr").
  - The signal reader in wfdb/io/_signal.py is not reached from rdheader or rdann (one-level AST check).
  - v3/no_dat_check.txt: rdheader and rdann pass on record I01 without its .dat file.
- Allowed claim: "No .dat (signal) loading detected by the no-dat test on record I01. The one AST flag is an annotation byte reader."
- Not allowed: "zero signal loading".

## Log

### 1. wfdb installed
- Command: pip install "wfdb[cloud]"
- Result: installed. wfdb 7.0.0 with extra packages (boto3, aiohttp, physionet).

### 2. RECORDS file created
- Command: python -c "import wfdb; wfdb.dl_files('incartdb', 'v3_data/incart', ['RECORDS'])"
- Result: RECORDS created by wfdb (299 bytes). First entries: I01, I02, I03, I04, I05.
- Note: this resolves Prerequisite B. RECORDS was not written by hand.

### 3. Full download
- Command: python -c "import wfdb; wfdb.dl_database('incartdb', 'v3_data/incart')"
- Result: finished with no error.
- Warning: DeprecationWarning, dl_database is deprecated (use download_records).
- File counts: .hea 75, .dat 75, .atr 75.

### 4. Guard test
- Command: python -c "import v3.guard_stage1a, wfdb; wfdb.rdrecord('test')"
- Expected: RuntimeError "signal loading forbidden in STEP-1A".
- Result: as expected.

### 5. AST source check
- Command: python -m v3.check_wfdb_calls
- Result: FLAGS: fromfile. STATUS: UNVERIFIED. Handled by D1.4 above.

### 6. No-dat test on record I01
- Command: python -m v3.check_no_dat_needed
- Result: PASS. rdheader OK (fs=257, 12 leads). rdann OK (2757 symbols).
- Warning: rdann is deprecated (use read_annotations). Accepted for STEP-1A.

### 7. Hash file
- Command: WriteAllLines with UTF-8 encoding without BOM, over v3_data/incart files sorted by name.
- Problem found: the first version was written with a UTF-8 BOM (bytes EF BB BF). Stage 2 reads plain UTF-8, so the first hash line would have failed.
- Fix: rewritten without BOM. First byte is 0x39.
- Expected line count: 226 (75 x 3 + RECORDS). Recheck after rewrite.

### 8. Environment lock
- Command: pip freeze | Set-Content -Encoding ascii v3\env_stage1a.txt

### 9. Commit and push
- Commit: 599c0c8 "STEP-1A: audit trail (guard, AST check, no-dat check, hashes, env lock)"
- Push: b48bf69..599c0c8 main -> main
- Files: 9 (inspect script, guard, AST check, no-dat check, __init__, two check outputs, hash file, env lock).

## Not yet done
- v3/lead_II_names_approved.txt: not created.
- Stage 1: not run.
- Stage 2: not run.
- v3/literature_log.md: not created.
- Optional hardening: change encoding to utf-8-sig when reading the hash file, RECORDS, and the approval file.

## Known warnings (accepted for STEP-1A)
- dl_database and rdann are deprecated in wfdb 7.0.0. The version is pinned. Migration would need a new change request and a new audit.
### 10. .gitignore fix and a stray file

- .gitignore: added "v3_data/" (line 28). The commit also removed a comment line "# Python & Env". This does not change any ignore rule.
- Commit bc5277c "Ignore v3_data (raw INCART data) in git", pushed to origin/main.
- A stray file named "-files v3_data" (1307 bytes) appeared in the project root. Its content was pager help text from a mis-typed command during the terminal problem. Its exact cause is not confirmed. It was never tracked by git. It was deleted after inspection.
- Checks after the fix: git check-ignore confirms v3_data/ is ignored; git ls-files v3_data returns nothing.

### 11. Stage 1 (read-only listing)

- Command: python -m v3.inspect_incart_metadata --stage 1
- Result: 75 records. .hea, .dat, .atr 75 each. One extra file without extension (RECORDS).
- Single-record test on I01: fs 257, 12 leads, 462600 samples (30 minutes), 2757 annotation symbols.
- rdann readable for all 75 records (no error lines).
- Unique lead names: AVF, AVL, AVR, I, II, III, V1 to V6. "ECG II" not present.
- Output: v3/stage1_sig_names.txt.
- Warnings: DeprecationWarning for rdann (accepted, see Known warnings).

### 12. Lead II approval

- File: v3/lead_II_names_approved.txt, dated 2026-12-28.
- Approved names: II only. Reason: "II" is present in the Stage 1 list, "ECG II" is not.

### 13. Stage 2 (metadata summary and raw comment dump)

- Command: python -m v3.inspect_incart_metadata --stage 2
- Before any output was written: SHA-256 of every .hea, .dat and .atr file was checked against v3/INCART_SHA256SUMS.txt, and the approval date and names were validated.
- Note: this hashing reads the bytes of .dat files for integrity only. No signal samples are parsed or loaded.
- Result: v3/incart_raw_comments.txt (8673 bytes) and v3/incart_metadata_summary.json.
- Checks with Python (not PowerShell): see the one-line check run after Stage 2. The PowerShell JSON parser failed on the keys 'N' and 'n', which differ only in case. This is a tool limitation, not a data error.
- Annotation symbols N and n are different symbols. The AAMI mapping in STEP-1B must treat them as separate symbols.
- Patient IDs: raw comments contain patient lines (for example " patient 1"). Cluster counting is deferred to STEP-1B, as planned.

### 16. Checks completed on 2026-12-28

- [x] Checksum: 226 of 226 local files match PhysioNet SHA256SUMS.txt (mismatch 0, no extra files). Publisher files copied to v3/INCART_PHYSIONET_SHA256SUMS.txt and v3/INCART_README.txt.
- [x] Patient count 32 (see entry 15).
- [x] README read. Confirms 75 records, 32 patients, 12 leads, 257 Hz, over 175,000 annotations. Does not list symbol meanings; refers to standard PhysioBank definitions.
- [x] Selection bias noted: CAD patients chosen for ischemia/ectopy; most had ventricular ectopy. For PREREG_V3 limitations.
- [x] Gain varies per record (250 to 1100 adu/mV). Handled by per-beat z-score.
- [ ] Meaning of symbols B and n: via wfdb ann_label_table (pending output).
- [ ] Pollard et al. 2026 DOI (retry; 503 on 2026-12-28).
- [ ] Novelty preprint reading (cited by INCART page).

### 17. Symbol meanings and proposed AAMI mapping (2026-12-28)

- Source for meanings: installed wfdb 7.0.0 table (wfdb.io.annotation.ann_label_table). The PhysioBank annotations web page returned 404 on 2026-12-28, so it is not cited.
- B = Left or right bundle branch block (1 beat). n = Supraventricular escape beat (32). + = Rhythm change (12, not a beat).
- Proposed rule: use the same AAMI lists as V2 (N: N, L, R, e, j; S: A, a, J, S; V: V, E; F: F; Q: Q, /, f). Symbols not in these lists are excluded from classes and their counts are reported.
- Proposed classes for INCART: N = N, R, j (153,676); S = A, S (1,960); V = V (20,013); F = F (219); Q = Q (6, descriptive only); excluded = +, B, n (45). Total 175,919.
- Sensitivity analysis (pre-specified in PREREG_V3 when written): map n to N.
- Status: PROPOSED, pending user acceptance and PREREG_V3 lock.
### 18. Pollard et al. 2026: publication check (2026-12-28)

- DOI https://doi.org/10.1038/s44360-026-00096-z returned HTTP 503 from Springer Nature ("Backend is unhealthy") on 2026-12-28. Not resolved yet.
- Interim check: PMC article PMC13641116, opened on 2026-12-28.
  - Title: PhysioNet As A Global Platform for Biomedical Research
  - Authors: Tom Pollard, Benjamin Moody, Li-wei Lehman, Brian Gow, Chrystinne Fernandes, Chen Xie, Alistair Johnson, Roger Mark, Thomas Heldt
  - Journal: Nature Health, 2026 Mar 26; 1(8): 792-795
  - DOI printed on the PMC page: 10.1038/s44360-026-00096-z (same DOI)
  - PMC marks it as an author manuscript in "final edited form" of the publisher's article.
  - Its reference list includes Moody and Mark 2001 (IEEE EMB Magazine 20: 45-50) and Goldberger et al. 2000 (Circulation 101: e215-e220). These match literature rows 1 and 3. Each still needs its own DOI check.
- Status: UNVERIFIED. Publication is confirmed by PMC, but the locked rule requires the DOI to resolve. Not blocking for PREREG_V3, because the dataset DOI 10.13026/C2V88N was verified on the PhysioNet page. Needed before manuscript citation.

### 19. AAMI mapping for INCART (supersedes the B exclusion in entry 17)

- Source of symbol meanings: installed wfdb 7.0.0 table (wfdb.io.annotation.ann_label_table). The PhysioBank web page was not reachable (404 on 2026-12-28).
- Counts (Stage 2 summary, annotation_symbol_counts): N 150410, R 3174, j 92, B 1, A 1944, S 16, V 20013, F 219, Q 6, + 12, n 32. Total 175919.
- Primary mapping (decision_log.md, D0.7 section 5):
  - N = N, R, j, B (count 153677)
  - S = A, S (count 1960)
  - V = V (count 20013)
  - F = F (count 219)
  - Q = Q (count 6), descriptive only
  - Excluded: + (rhythm change, not a beat), n (supraventricular escape, not an AAMI class)
- Sensitivity (secondary): n mapped to N.
- Change from entry 17: B moved from excluded to N. Reason: B means left or right bundle branch block. AAMI class N already includes L and R beats, so B belongs with them. The effect is one beat.
- Cross-check: Ayub & Mosleh's INCART N count is 153677, which equals our N without B plus one. Their mapping and this one agree.
- Status: PROPOSED until the user accepts it. Date of acceptance: ____.

### 22. Reconciliation and limitations (2026-12-30)
- Entry 19: B to N was accepted on 2026-12-29 (decision_log.md D0.7, commit ab0ef65). Its PROPOSED line is superseded.
- The "Not yet done" list is superseded by entries 11 to 13. The open box for symbols B and n is resolved by entry 17. The B exclusion in entry 17 is superseded by entry 19.
- Entries 14, 15 and 20 were not in the history at ab0ef65. Any entry marked "recorded late" is a later write-up, not an original record. The ab0ef65 commit message names entry 20 but did not contain it.
- Guard limitation: v3/guard_stage1a.py rebinds only wfdb.rdrecord. rdsamp, read_record and module-level rdrecord are not blocked. The AST flag list also misses the real loader _rd_segment. No evidence was found that STEP-1A loaded signals. Proposed correction: replace name patching with a sys.addaudithook check that refuses to open .dat files under the INCART folder, tested against each loader before it is relied on.
- Hash verification depends on line endings: DATA_ENV_LOCK.json and 38 of 47 files in v2/results/SHA256SUMS.txt match only with CRLF. Verify with CRLF; locked files are not rewritten.


### 23. Work after entry 22 (written 2026-12-31)
- D0.9 accepted the protocol items; preprocessing, analysis and training code added (e576552 and the commit after it).
- V3 training: 20 runs, manifest committed at e13a4f0. Checkpoints are kept locally with a zip backup; they are not in git.
- Detector gate: script committed at 6ed1026, result at 7ca1148, passed (pooled sensitivity 0.9965, PPV 1.0000).
- PREREG_V3 draft and runner committed at 6950c64. A rehearsal on DS1-Val ran. A technical review then found the items now decided in D0.10.
- The comment in v3/preprocess.py calling P10 "not yet accepted" is stale (P10 was accepted in D0.9). The file is left unchanged because the training manifest fingerprints it.
- No INCART signal has been processed by a model or detector.

### 24. Pre-registration hardening (2026-12-31)
- Full-hash, single-commit registration record; content comparison of frozen files; test value removed from the wfdb check; preflight mode; result file written atomically. No INCART signal processed by a model or detector.

### 25. Preflight finding and D0.12 (2026-12-31)
- First preflight stopped: scaled annotation outside the signal. A header and annotation check of all 75 records found 7 records with one negative position each, none past the end, no duplicate beat positions.
- v3/run_incart.py and PREREG_V3 changed as in D0.12. No INCART signal processed.

### 26. Official INCART run (written 2027-01-01)
- OSF registration https://osf.io/efmt3/, shown as registered 2026-12-31 6:40 PM. Registered code b14e1ff.
- One attempt in attempts.log: 2026-12-31T17:28:25Z, HEAD 1e044ff. Result committed at 8e2380c.
- H1: d=+0.0124, 97.5% interval [-0.0022, +0.0220]: no difference detected.
- H2: d=-0.0732, 97.5% interval [-0.0800, -0.0596]: success.
- OSF approval: the owner states he approved by the email link on 2026-12-31; exact time to be checked.
- No frozen file and no primary analysis was changed after the run.
