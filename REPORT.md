# AIH Community Project Report

Date: 2026-04-06

## What This Report Is

This report is not only about the current prototype.

It is a point by point guide for what the actual project should become if we continue this into a more complete multi-agent recommendation system for banking.

The current repository already proves the central experiment:

- Option 1: LLM-only systems can generate plausible recommendations
- Option 2: ML + LLM systems are more stable, more measurable, and easier to justify

The real project should now build on that result with a cleaner production architecture.

## Core Direction

The final system should be a hybrid recommendation platform with four major layers:

1. Data and backend layer
2. ML and recommendation layer
3. Agent and reasoning layer
4. RM-facing product layer

The job of the final system is simple:

- take raw banking data
- engineer decision-ready features
- predict opportunity scores
- rank valid product recommendations
- explain them clearly to the Relationship Manager

## 1. Backend

### Recommended stack

- Language: Python
- API framework: FastAPI
- Core data libraries: Pandas, NumPy

### Why this is the right choice

- Python is already the natural fit for ML, feature engineering, and LLM integration.
- FastAPI is clean, fast, and easy to split into modular services.
- Pandas and NumPy are enough for the first serious implementation of ingestion, feature engineering, and offline experiments.

### What the backend should actually do

- expose APIs for customer lookup, recommendation generation, and explanation retrieval
- manage dataset ingestion and validation
- trigger feature engineering pipelines
- call trained ML models
- call the LLM explanation layer
- store feedback from RMs

### Suggested backend modules

- `app/api/` for FastAPI routes
- `app/services/` for recommendation orchestration
- `app/data/` for loaders and repository classes
- `app/features/` for feature engineering
- `app/models/` for trained model wrappers
- `app/ranking/` for rule filters and ranking logic
- `app/agents/` for agent workflows
- `app/llm/` for prompts, provider clients, and explanation templates

## 2. Database and Data Stack

### First choice

- Postgres

### Second choice

- MongoDB

### Recommendation

Use Postgres as the main system database.

### Why Postgres should be primary

- banking data is naturally structured
- customer, transaction, recommendation, and feedback tables fit relational design well
- SQL is much easier for analytics, filtering, joins, and dashboard queries
- it works well with FastAPI and common Python tooling

### Where MongoDB still helps

MongoDB can still be useful later for:

- raw agent conversation logs
- flexible prompt traces
- unstructured explanation storage

### Suggested core tables

- `customers`
- `accounts`
- `transactions`
- `engineered_features`
- `proxy_targets`
- `model_predictions`
- `recommendations`
- `rm_feedback`
- `prompt_logs`

## 3. ML Layer

### Primary model

- CatBoost

### Why CatBoost is the best first choice

- the project is centered on structured tabular banking data
- categorical variables such as occupation and channel can be handled well
- it usually gives strong performance without excessive preprocessing
- it is good for fast experimentation and strong baselines

### Alternative models worth including

- TabPFN if the usable training dataset stays small
- XGBoost
- LightGBM
- Logistic Regression as a simple baseline for comparison

### What we should actually model

Since true product labels are missing, the system should first learn proxy tasks such as:

- high value customer
- high activity customer
- credit worthiness proxy
- product-specific uptake likelihood proxies if we define them carefully

### What Phase 2 in the real project should include

- offline feature store build
- proxy target definition notebook and documentation
- model training pipeline
- holdout evaluation
- feature importance extraction
- model registry or version tracking

### Explainability we should add

- SHAP values for each recommendation
- global feature importance plots
- per-customer top contributing signals

This is important because business users trust explanations more when they can see both model output and contributing factors.

## 4. Recommendation System Design

### Recommended recommendation architecture

Hybrid system:

- rule based filtering
- ML prediction
- ranking layer

### Why this is better than pure collaborative filtering

Collaborative filtering is useful when you have strong historical product interaction data.

Right now, this project does not have that.

So for the actual project:

- content-style reasoning should come from engineered customer features
- ML should estimate opportunity and fit
- business rules should enforce eligibility and sanity checks
- ranking should decide the final order

### Practical recommendation flow

1. Pull customer and transaction context
2. Create engineered features
3. Score customer on proxy and product opportunity models
4. Remove invalid products using business rules
5. Rank remaining products
6. Pass top recommendations to the LLM layer for explanation

### Where collaborative filtering may fit later

If the team later gets real product uptake history, then collaborative filtering or a stronger hybrid recommender can be added as another ranking signal, not as the first foundation.

## 5. AI Agent Layer

The final system should become a true multi-agent system, but with each agent doing one clear job.

### Recommended agent responsibilities

#### Spending Trend Agent

- Purpose: detect spending pattern direction and unusual movement
- Suggested techniques: time series summaries, trend features, rolling averages, seasonality indicators

#### Life Stage Agent

- Purpose: classify likely life stage or segment pattern from age, behavior, and transaction structure
- Suggested techniques: classification model plus rule support

#### Financial Capability Agent

- Purpose: estimate affordability or financial strength
- Suggested techniques: regression or score model using balance, volatility, transaction amount, and stability indicators

#### Opportunity Detection Agent

- Purpose: rank product opportunities from all upstream signals
- Suggested techniques: ranking model or weighted scoring layer

### Important design principle

These agents should not be separate chatbots.

They should be separate decision components with well-defined inputs and outputs.

That will make the system easier to test and explain.

## 6. LLM Layer

### Good practical options

#### Option 1

- Groq + LLaMA or Mixtral

Why this is useful:

- fast inference
- low cost
- easy for demos and iterative development

#### Option 2

- Hugging Face + open models

Why this is useful:

- more open
- can be run locally later
- better control over deployment

### Candidate models to evaluate

- Gemma
- LLaMA 3 8B
- Mixtral 8x7B
- Phi-3

### What the LLM should do

- explain model outputs
- translate proxy scores into RM language
- generate a pitch strategy
- answer follow-up questions such as why a recommendation was made

### What the LLM should not do

- invent product fit without model support
- replace ranking logic
- act as the only reasoning engine

### RAG

RAG should be added only if we want the LLM to reference:

- product brochures
- policy documents
- eligibility rules
- RM playbooks

That would make explanations more grounded and auditable.

## 7. Frontend

### Recommended final frontend

- React + Tailwind

### Why this should be the main choice

- better for team collaboration
- easier to scale into a real dashboard
- easier to make role-based screens later
- cleaner component structure than a growing Streamlit app

### Where Streamlit still fits

Streamlit is still a good fallback for:

- early experimentation
- internal demo builds
- data-science-first prototype screens

### My recommendation

- keep Streamlit for the experiment and immediate demos
- move to React + Tailwind when Phase 3 becomes a real dashboard build

## 8. Hosting

### Practical hosting choices

- Backend and ML APIs: Render, Railway, or Supabase-connected services
- Frontend: Vercel
- LLM provider: Groq, Hugging Face, or local deployment later

### Recommended early deployment path

1. Vercel for frontend
2. Render or Railway for FastAPI backend
3. Postgres database hosted through Supabase or Render
4. Groq for fast explanation calls at demo stage

This is probably the lowest-friction setup for a student or prototype team.

## 9. Tentative System Flow

The actual project should follow this flow:

Raw Banking Data in Postgres  
↓  
Feature Engineering  
↓  
ML Models such as CatBoost  
↓  
Prediction Scores  
↓  
Ranking Engine  
↓  
LLM Explanation Layer  
↓  
RM Dashboard

### What this means in implementation terms

- Postgres stores raw and processed data
- feature jobs convert raw data into reusable model inputs
- ML models score each account
- ranking combines scores with business validity rules
- LLM converts machine output into RM-friendly reasoning
- frontend shows recommendation, confidence, explanation, and pitch strategy

## 10. Features We Should Add In The Real Project

### Feedback loop

This should be added as soon as possible.

Why:

- RM accept or reject feedback is the bridge from experiment to learning system
- it gives us the first real business label stream
- it will make later retraining much more meaningful

### Explainability layer

Add:

- SHAP values
- feature importance panels
- plain-language explanation from LLM

This should be a first-class feature, not an afterthought.

### Conversational layer

Useful example:

- "Why did the system recommend a loan to this customer?"

This can be built as a controlled explanation interface over model outputs and product documents.

### Multi-armed bandits

This is a future feature, not an early feature.

Why:

- it is powerful for adaptive recommendation
- but it only becomes meaningful once there is real online feedback

So it should be treated as later-stage experimentation, not MVP scope.

## 11. Testing Strategy

### Datasets already useful for experimentation

- `bank transaction dataset for fraud detection`
- `bank statements dataset`

### What we should test

- data validation
- feature engineering correctness
- model training reproducibility
- ranking correctness
- API responses
- LLM explanation quality
- UI behavior for representative customer cases

### What good testing looks like in this project

- unit tests for feature and ranking logic
- regression tests for representative customer examples
- offline evaluation notebooks
- a short fixed demo set of accounts for presentation

## 12. Recommended Real Project Build Order

### Phase A

Stabilize the current experiment repo

- clean docs
- finalize product catalog assumptions
- lock proxy target definitions
- keep the Streamlit comparison app working

### Phase B

Build the real backend and model services

- FastAPI service
- Postgres schema
- training pipeline
- model loading and scoring endpoints

### Phase C

Build the real dashboard

- React + Tailwind frontend
- account search
- recommendation cards
- explanation panels
- feedback capture

### Phase D

Add business intelligence and advanced features

- SHAP explainability
- conversational why-agent
- RAG over product docs
- online learning or bandit experiments

## 13. My Direct Recommendation

If the goal is to impress the team and still stay practical, this is the path I would recommend:

1. Keep the current repo as the experiment sandbox
2. Use CatBoost as the main structured-data model
3. Use FastAPI + Postgres for the real service layer
4. Use Groq first for explanations because it is fast and easy for demos
5. Move to React + Tailwind when the dashboard becomes a serious deliverable
6. Add feedback capture before adding advanced ideas like bandits

## 14. Final Take

The actual project should not be a single smart prompt.

It should be a layered system where:

- ML detects opportunity
- ranking decides priority
- LLM explains the decision
- agents separate different reasoning jobs
- the dashboard helps RMs act on the result

That is the version of this project that will feel like a real multi-agent recommendation system rather than a prototype.
