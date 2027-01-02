# Historical Decision Recovery Report (V3)

Role: Repository & Technical Auditor. Read-only.
Repository: https://github.com/sayeduzzaman-hamim/cg-arrhythmia-edge-ai
HEAD at audit: `ab0ef6501cacd1473999f4e38d50d97bed5a7b62` (2026-12-29 13:03:02 +06:00). Audit run 2026-12-29 to 30.

## 1. Result

**The original text of D0.1 to D0.6 was not recovered.** Only later references and summaries exist in the history that was searched.

## 2. What was searched

| Item | Result |
|---|---|
| Remote refs (`git ls-remote`) | `main` (`ab0ef65`) and tag `v2-report-b48bf69` (`b48bf69`). No other branch, tag or pull-request ref was listed |
| Mirror clone | 47 commits, 240 packed objects |
| Every blob of every commit, including notebooks | Pattern search for D0.x, D1.2 to D1.4, STEP-n, entry 14/15/20 |
| Commit messages | Searched |
| Deleted or renamed files | One rename: `Copy_of_https_colab_research_google_com_.ipynb` to `01_signal_preprocessing.ipynb` (`ddefb56`). No deletion. No renamed decision document |
| Lines removed from the two V3 logs | One: the D0.7 "PROPOSED" status line, removed in `ab0ef65` |
| `git fsck --unreachable --dangling --no-reflogs` | No output |

**Not inspected**
- The owner's local Git database (`E:\cg-arrhythmia-edge-ai`), its reflog, stashes and uncommitted files. A clone does not receive unreachable objects, so the empty `fsck` result says nothing about the local machine.
- The GitHub activity page (force-push history). The fetch was refused by this session's URL allowlist.
- Anything outside the repository (chats, notes, OSF).

## 3. Classification

A = recovered from Git history. B = found in current repository. C = mentioned, original content unavailable. D = not found in searched history.

| ID | Class | Status as recorded | Evidence |
|---|---|---|---|
| D0.1 | C | "Locked in STEP-0" (summary) | `v3/decision_log.md` L5-6, `c63d8bb` |
| D0.2 | C | Locked; later amended by D0.7 | L5-6, L8 |
| D0.3 | C | Locked (covered only by the range "D0.1 to D0.6"; never named alone) | L5-6 |
| D0.4 | C | Locked; amended by D0.7; former H1a/H1b demoted to secondary | L8, L33 |
| D0.5 | C | Locked; amended by D0.7 | L8 |
| D0.6 | C | Locked; amended by D0.7; Random Forest item said to be unchanged | L8, L34 |
| STEP-0 | C | "locked before this log" | `v3/execution_log.md` L12 (`db256dd`); `decision_log.md` L6 |
| STEP-1A | B (execution record) | Work recorded; no formal ACCEPTED line written | `execution_log.md` L1, L11-16 |
| STEP-1A acceptance line | C | Recorded as never written | L13 |
| D1.2 | C | Proposal; user proceeded without a formal ACCEPTED line | L15-16 |
| D1.3 | C | Same; never named alone, only within "D1.2 to D1.4" | L15-16 |
| D1.4 | B | Proposal / reviewed exception; same L15-16 caveat | L18-27 (`db256dd`) |
| Entry 14 | D | Unknown | No mention found |
| Entry 15 | C | Unknown | Cited at L118 (`5725310`): patient count |
| Entry 20 | C | Unknown | Named only in the commit message of `ab0ef65` |

## 4. Recovered text (verbatim excerpts)

**D0.1 to D0.6**, `v3/decision_log.md` L5-6:
> Locked in STEP-0 (ACCEPTED: STEP-0). Not repeated here.

This is a later statement about the decisions, not their content.

**Later references to their content** (not recovery):
- L33: "FULL vs CNN-only and FULL vs RR-only MLP (previously D0.4 H1a and H1b)."
- L34: "Random Forest benchmark (D0.6 unchanged)."

**D1.4**, `v3/execution_log.md` L18-27, heading "Decision D1.4 (fromfile flag, reviewed exception)". It keeps the status UNVERIFIED for the AST flag, allows only the claim that no `.dat` loading was detected by the no-dat test on record I01, and forbids the claim "zero signal loading".

**Class A item (earlier version of D0.7).** At `c63d8bb` (2026-12-29 12:42:11) D0.7 read:
> Status: PROPOSED. Change to ACCEPTED with the date when the user accepts.

At `ab0ef65` (13:03:02) it became "ACCEPTED on 2026-12-29 by user." (L9). The same commit added "No direction is assumed", the matching details, the detector-learning line and the B-to-N acceptance line.

## 5. Entry 20

The `ab0ef65` message ends "matching and learning notes; entry 20", but the commit changes only `v3/decision_log.md`. No `execution_log.md` version contains an entry 20. Whether it was drafted and not saved, or not staged, cannot be determined from the repository.

## 6. Recovered and missing

- **Recovered in full:** D1.4 (present in the current tree); the earlier PROPOSED status of D0.7.
- **Missing content:** D0.1 to D0.6, the STEP-0 record, D1.2, D1.3, entries 14, 15 and 20.
- **Where to look next (owner only):** local reflog and stashes, editor local history (PyCharm Local History), the chats or notes in which STEP-0 was accepted. Anything recovered there should be added as a dated, labelled late entry, not back-dated.
