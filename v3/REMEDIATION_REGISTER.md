# V3 remediation register (2026-12-30)

Source: independent scientific audit (AUD IDs), technical verification follow-up and historical recovery report, all at commit ab0ef65.

Status words: DOC-FIXED = corrected in documents; PROPOSAL = waiting for owner approval (see PROTOCOL_PROPOSALS.md); CODE = code not written yet; OPEN = unresolved.

| ID | Severity | Finding | Action | Status |
|---|---|---|---|---|
| AUD-01 | Critical | V1 local_rr uses future beats | README qualified; V3 uses the V2 RR formula with a unit test | DOC-FIXED, CODE |
| AUD-02 | High | D0.1-D0.6, PREREG_V3, V3 code missing | Recorded as unrecovered; new self-contained PREREG_V3 | OPEN |
| AUD-03 | High | H1/H2 outcome rules incomplete | P1, P2 | PROPOSAL |
| AUD-04 | High | ECE, Q, zero support undefined | P3, P4, P5 | PROPOSAL |
| AUD-05 | High | DS1-Val role contradicts itself | P6 | PROPOSAL |
| AUD-06 | High | Matching boundary text differs from code | Documented; parameter unchanged (P11); local test pending | DOC-FIXED, PROPOSAL |
| AUD-07 | High | INCART preprocessing and alignment undefined | P10 | PROPOSAL |
| AUD-08 | High | README claims unsupported | README rewritten | DOC-FIXED |
| AUD-09 | High | F and S concentrated in few records | Keep 4-class primary; add secondary reporting (P12) | PROPOSAL |
| AUD-10 | High | Novelty overlap | Literature check before manuscript; cited DOIs still UNVERIFIED | OPEN |
| AUD-11 | Medium | Waveform and filter use future samples | Rename NOLOOK to NoPostRR; offline wording (P7) | PROPOSAL |
| AUD-12 | Medium | Records 201/202 same subject | README discloses; training choice P9 | DOC-FIXED, PROPOSAL |
| AUD-13 | Medium | Excluded symbols distort RR | P10 | PROPOSAL, CODE |
| AUD-14 | Medium | Log inconsistencies, missing entries | Dated corrections added | DOC-FIXED |
| AUD-15 | Medium | Edge benchmark not part of V3 question | No latency claim in V3 | DOC-FIXED |
| AUD-16 | Low | Full training mapping not written | P10 | PROPOSAL |
| AUD-17 | Low | Reproducibility gaps (line endings, wfdb version) | Line-ending rule recorded in execution log | DOC-FIXED, OPEN |
| TECH-G | - | Stage 1A guard can be bypassed | Limitation recorded; replacement proposed | DOC-FIXED, CODE |


## Status update 2026-12-31 (the table above is as of 2026-12-30)
AUD-01, 03, 05, 06, 08, 11, 12, 15, 16: addressed. AUD-04 (zero-support count), 07 (offset report), 09: addressed in D0.10 changes. AUD-02: PREREG and code exist; D0.1 to D0.6 stay unrecovered. AUD-10, AUD-17 and the STEP-1A guard: open. AUD-14: reconciled by log entries 22 and 23.
