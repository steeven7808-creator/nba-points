# Development Log

## 2026-12-27: Data fetching
Spec: `docs/specs/01-data.md`

### 1. The home/away rule had exceptions
- The spec required one home and one away team per game. In 10 neutral-site games, both teams are listed with "@".
- Decision: list the 10 games as explicit exceptions instead of loosening the rule, so any new anomaly still fails the tests.
- Note: some neutral-site games in 2022-23 and 2023-24 still use "vs.", so the home/away feature must handle both formats.

### 2. All tests passed, but 2022-23 had one extra row
- An early query returned 25,894 rows; the saved file has 25,895. None of the 38 tests caught it.
- Cause unknown. Three repeat requests all matched the saved file.
- Follow-up: add a manifest with row counts and SHA-256 hashes.
