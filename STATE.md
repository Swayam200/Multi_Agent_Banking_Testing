# State

## Current Status

- Repository initialized for planning on 2026-04-06
- Git repository initialized on branch `main`
- Core GSD-ready project documents created
- GSD is installed locally for Codex under `.codex/`
- Phase 1 baseline is implemented with schema validation, account aggregation, benchmark calibration, and heuristic recommendation output
- Phase 2 hybrid pipeline is implemented with feature engineering, proxy targets, CatBoost models, ranking, and explanation output
- Streamlit comparison UI is implemented in `app.py` and verified after the layout fix
- Local `.venv` created and UI dependencies installed for verification
- Local dataset detected at `dataset/bank_transactions_data_2.csv`
- Local dataset contains an extra `Location` column, which is currently treated as out of scope and must be ignored

## Current Milestone

- Milestone 1: Architecture Comparison Experiment

## Current Phase

- Phase 2 implemented and ready for team review

## Locked Decisions

- The project is an experiment comparing LLM-only vs ML + LLM architectures
- The dataset scope is restricted to the fields documented in `PROJECT.md`
- Phase 1 is the LLM-only MVP baseline
- Phase 2 is the CatBoost-based hybrid pipeline
- Phase 3 adds dashboard and feedback capabilities

## Working Assumptions

- Product recommendations will be derived through documented proxy logic and explicit eligibility rules, not hidden labels
- The implementation stack can be chosen during GSD discussion and planning
- Evaluation will combine qualitative RM usefulness with ML metrics for the hybrid system

## Open Items for GSD Discussion

- Exact product catalog or recommendation classes to expose to the RM
- Whether the current proxy target definitions are acceptable for the experiment write-up
- Whether Phase 3 should be Streamlit-first or migrated to a fuller dashboard stack
- Evaluation protocol and sample accounts to use in the final team presentation

## Next Recommended Actions

1. Review `REPORT.md` with the team and validate whether the Phase 2 proxy labels and product mappings are acceptable for presentation
2. Use the Streamlit UI to demo representative accounts and note where Option 1 and Option 2 diverge
3. Start Phase 3 planning for dashboard polish, feedback capture, and final presentation flow
