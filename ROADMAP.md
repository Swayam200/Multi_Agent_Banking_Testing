# Roadmap

## Milestone 1: Architecture Comparison Experiment

Goal:

Establish a clean experimental comparison between an LLM-only baseline and a hybrid ML + LLM system for banking cross-sell recommendations.

## Phase 1: LLM-Only MVP

Objective:

Create the baseline system and make its limitations visible.

Deliverables:

- Dataset loading and validation against allowed fields
- Account-level aggregation pipeline
- LLM prompt template for RM-facing insights
- Baseline recommendation output format
- Notes on inconsistency, prompt sensitivity, and explainability limitations

Success criteria:

- The system can generate structured insights for an account using only aggregated data.
- The output is usable enough to inspect but clearly limited as an experimental baseline.

## Phase 2: ML + LLM Hybrid

Objective:

Implement the feature-engineered pipeline and compare it against the baseline.

Deliverables:

- Feature engineering pipeline grouped by `AccountID`
- Proxy target definitions
- CatBoost training and scoring
- Ranking engine
- LLM explanation layer using model outputs
- Comparison report against Phase 1

Success criteria:

- The hybrid pipeline produces scored recommendations.
- The hybrid output is more consistent and explainable than the LLM-only baseline.
- Quantitative metrics are available for the ML portion.

## Phase 3: RM Experience Layer

Objective:

Make the experiment usable for demonstration and feedback capture.

Deliverables:

- RM dashboard or analyst-facing interface
- Recommendation review workflow
- Feedback capture design for accept / reject outcomes

Success criteria:

- A user can inspect recommendations, reasoning, and suggested RM pitch strategy.
- The design leaves a clear path for future retraining from collected feedback.

## Execution Order

1. Finalize repository scaffold and working assumptions
2. Complete Phase 1
3. Complete Phase 2
4. Add Phase 3 interface and feedback loop

## Risks to Manage

- Dataset constraints may be violated if unsupported features are introduced
- Proxy targets may be weak if not carefully defined
- Product recommendation logic may become hand-wavy if mapping rules are not explicit
- LLM outputs may drift unless prompts and schemas are controlled
