# OaaS: cash-constrained operations research for merchants

OaaS is a decision engine for merchants that must choose inventory actions under uncertain demand, supplier constraints, shelf-life limits, and limited cash.

The first product is a weekly replenishment plan that tells a merchant what to buy, when cash will leave the business, what service and waste to expect, and what it costs to do nothing. Recommendations remain reviewable and require merchant approval before execution.

## Product wedge

The initial customer is an inventory-heavy merchant with enough SKU and supplier complexity that spreadsheets produce inconsistent purchase decisions, but without a planning team that can build and maintain an optimization model.

The first paid workflow is:

1. Import inventory, supplier terms, demand history, and a cash budget.
2. Generate demand and lead-time scenarios.
3. Produce feasible replenishment options for each SKU-location.
4. Select a plan under a cumulative cash ledger and supplier rules.
5. Explain each recommendation in merchant terms.
6. Export a reviewable purchase plan and record the merchant's decision.

The product should show the selected action, quantity, expected contribution, payment weeks, service level, sell-through, expected waste, price of cash, and cost of doing nothing.

## Why the optimization matters

A forecast alone does not decide which orders a cash-constrained merchant can afford. OaaS combines the forecast distribution with:

- cumulative cash capacity rather than independent weekly caps;
- supplier minimum order value, MOQ, case-pack, payment terms, and price tiers;
- uncertain lead times and correlated demand scenarios;
- FEFO and shelf-life constraints for perishable stock;
- service, waste, volume, CVaR, and sell-through controls;
- explicit null options so the cost of not ordering is visible;
- a price of cash derived from relaxed ledger duals;
- reproducible input snapshots, model versions, solver statuses, and diagnostics.

A change that makes an invalid plan look better is a regression even when HiGHS reports `OPTIMAL`.

## Current repository state

The current `main` branch contains the framework-independent numerical engine under `backend/src/engine`, plus the first canonical CSV ingestion boundary under `backend/src/modules/ingest`.

| Component | Current responsibility |
| --- | --- |
| `quantile.py` | Monotone quantile functions, inverse transforms, CDFs, sampling, and fingerprinting |
| `scenarios.py` | Correlated daily demand, supplier lead-time shocks, common random numbers, and reduction |
| `leadtime.py` | Shifted lognormal and gamma lead-time fits with hierarchical shrinkage across suppliers |
| `contracts.py` | Economic, supply, lot, scenario, option, ledger, and plan contracts |
| `fefo.py` | Lot-aware sellability and perishable delivery probabilities |
| `curves.py` | Marginal-value curves, cumulative option values, critical ratios, and candidate caps |
| `options.py` | Case-pack, MOQ, tier, payment, and scenario-value candidates |
| `ledger.py` | Conservative cumulative cash capacity and feasibility checks |
| `milp/master.py` | Supplier-linked master model with cash, tiers, service, volume, CVaR, and sell-through rows |
| `milp/duals.py` | Ledger duals, suffix payment prices, and reduced costs |
| `milp/lagrangian.py` | Cash pricing, Lagrangian bounds, option choice, and repair helpers |
| `milp/runner.py` | Stable snapshot hashing, inline solves, and subprocess-isolated solves with time and memory fences |
| `explain.py` | Merchant-facing explanations of selected options with honest interval labels |
| `censoring.py` | Stockout flags and conservative exclusion or imputation of censored sales |
| `forecast.py` | Demand classification, sparse-safe statistical baseline forecasts, reproducibility metadata, pinball loss, coverage, and rolling-origin evaluation |
| `evaluation.py` | Deterministic rolling-origin backtest metrics with pinball loss, coverage, MAE, and bias |
| `shadow.py` | Pure historical replenishment simulation for read-only shadow evaluation |
| `imports.py` | Pure canonical import contracts and explicit data-quality fallback states |
| `synth.py` | Deterministic merchant fixtures for tests and examples |
| `modules/ingest/csv_import.py` | CSV parsing into canonical contracts with rejected-row diagnostics and parser dispatch |
| `modules/ingest/service.py` | Tenant-scoped inventory snapshot upserts for the nightly ingestion task |

The current engine suite contains **552 tests** and reaches **100% coverage** for `src/engine` on the locked environment. The ingest boundary is covered by focused unit tests. The engine suite is pure and does not require a database, Redis, Docker, or a network connection.

## Numerical model decisions

The corrected optimization model is the implementation contract.

1. **Cash is cumulative.** Conservative cumulative receipts are compared with committed payables and planned outflows over the horizon.
2. **Supplier use is linked.** Every selected supplier option activates the supplier and its fixed-fee and minimum-order-value rules.
3. **Tiers are earned.** A discounted option is legal only when its tier is active and its qualifying volume is met.
4. **Shelf life is explicit.** Guaranteed life remaining at receipt is reduced by the customer's minimum-life promise. Lead time is not itself shelf life.
5. **Options precede the master.** Scenario detail is compressed into option attributes instead of expanding the master by scenario.
6. **Cash prices use suffix duals.** The price of an outflow in a payment week is the suffix sum of cumulative-ledger duals. It is an explanation and pricing signal, not an integer marginal-value promise.
7. **Failure states are first-class.** Cash-short, infeasible, timeout, memory-cap, killed, and solver-error outcomes must not become recommendations.

## Delivery sequence

### Phase 0: numerical contract and developer usability

**Goal:** make the engine safe to use as a library and easy to validate in CI.

Current main already provides stable scenario fingerprints, canonical solver snapshot hashes, model versions, subprocess solve fences, golden instances, Lagrangian helpers, ablation tests, and the pure engine test suite.

Landed since the first cut of this list:

- `ScenarioSet.__post_init__` rejects non-3-D daily demand, empty scenario/SKU/horizon axes, non-finite or negative demand, non-finite/negative/fractional/out-of-horizon lead times, and weights that are negative or do not sum to one.
- `SkuEconomics` rejects non-finite price, unit cost, holding/lost-sale/disposal costs, leftover value, and inventory position, so a NaN or infinity cannot reach the optimizer.
- Property-based tests prove malformed inputs fail before model construction, including the scenario-array and economics cases above.
- `backend/scripts/engine_example.py` is the standalone end-to-end example: scenarios, options, a ledger, a plan, and the printed decision explanation.
- The engine-purity guard fails if the numerical package imports FastAPI, SQLAlchemy, Redis, or a provider SDK.
- `.github/workflows/tests.yml` enforces the engine-only test command and the 100% coverage gate.

Remaining work:

- Keep the validation boundary in step with every new economic or option field where a non-finite value could otherwise reach the optimizer.

**Exit criteria:** invalid inputs fail with clear contract errors; the example runs from the locked `uv` environment; the engine suite remains independent of application services; and the test command remains at 100% engine coverage.

### Phase 1: first replenishment pilot

**Goal:** produce a ranked, reviewable purchase plan for one merchant.

Build the smallest complete workflow:

- canonical imports for products, locations, inventory snapshots, open purchase orders, supplier terms, costs, and weekly cash budgets;
- a nightly inventory snapshot and explicit stockout flags;
- data-quality gates for history, cost, supplier, MOQ, case pack, and lead-time terms;
- a statistical forecast baseline with an occurrence-rate fallback for intermittent and lumpy data. **Done:** `engine.forecast.baseline_forecast` records the method, fallback state, model version, and input hash;
- persisted planning runs with input hash, model version, scenario metadata, solver status, objective, gap, and diagnostics;
- a reviewable action queue with approve, edit, reject, and audit events;
- CSV export of purchase orders and plan explanations.

**Exit criteria:** a pilot merchant can upload data, run a plan, inspect every selected option, and export a purchase order. Missing terms or insufficient history produce an explicit fallback state instead of false precision.

### Phase 2: forecast quality and cash explanations

**Goal:** improve decisions without making the solver opaque.

- rolling-origin backtests with pinball loss, interval coverage, and a naive baseline;
- stockout-aware training data and conformal interval calibration by segment;
- location-level forecasts with pooling for sparse locations;
- fresh out-of-sample evaluation for service, cash minimum, margin, waste, and CVaR;
- merchant explanations for cash price, reduced cost, tier savings, and the cost of not acting;
- model versioning and data hashes for every forecast.

Evaluation scenarios must be independent from optimization scenarios. A model should be promoted only when it improves the selected business objective against a stated baseline.

### Phase 3: markdown and transfer actions

**Goal:** make cash release and inventory movement first-class actions.

- non-perishable markdown options with monotone price ladders, MAP rules, margin floors, dwell time, and change fees;
- liquidation as a bounded action with channel capacity and near-term proceeds;
- warehouse-to-store transfers using source and destination value curves and lane constraints;
- one combined cash ledger in which markdown and liquidation proceeds can fund replenishment.

Perishable policies should use a bounded cohort dynamic program or a tested policy-search approximation. Transfer and markdown actions must pass fresh-scenario evaluation and cash-feasibility tests.

### Phase 4: integrations and commercial controls

**Goal:** connect the engine to merchant workflows without automatic execution.

- CSV-first canonical import and plan export;
- Shopify read-only synchronization for pilot merchants that use Shopify as their commerce system;
- Google Sheets import and export for supplier terms, cash budgets, overrides, mappings, and review;
- Amazon Selling Partner API read-only synchronization;
- CSV mappings for supplier terms and a review screen for rejected or ambiguous rows;
- encrypted connector tokens, webhook verification, idempotent syncs, and tenant-scoped access;
- API keys, asynchronous plan jobs, usage limits, and one entitlement model;
- billing for direct customers through the selected payment provider.

Approval remains explicit until outcome tracking is trustworthy. Write-back actions stay behind feature flags and require audit, rollback, and shadow-mode controls.

## Shopify integration

Shopify should be the commerce-system source of truth for merchants that use it. Google Sheets remains the human-managed surface for supplier terms, cash budgets, manual overrides, mappings, and review. OaaS remains authoritative for normalized snapshots, scenarios, plans, approvals, and audit history.

The initial Shopify connector is read-only and should map the following data into the canonical contracts:

| Shopify data | OaaS use |
| --- | --- |
| Products and variants | Product, SKU, barcode, unit, and status identity |
| Locations | Inventory location and fulfillment context |
| Inventory levels | On-hand and available inventory by SKU and location |
| Orders and order lines | Historical demand and sales history |
| Fulfillments | Fulfillment channel and operational timing |
| Refunds and cancellations | Demand corrections and realized-margin inputs |
| Selling prices | Revenue and margin inputs |
| Inventory adjustments | Reconciliation and anomaly detection |

New work should use the [GraphQL Admin API](https://shopify.dev/docs/api/admin-graphql). The REST Admin API is legacy, and Shopify requires new public apps to use GraphQL. The connector should use merchant-approved least-privilege scopes and offline access tokens for background synchronization.

Historical imports should use pagination or bulk operations. Incremental synchronization should use `updated_at` filters where available. Requests should run through a tenant-scoped queue that observes GraphQL query cost, caches reusable data, and applies adaptive backoff when a shop approaches its throttle limit.

Webhooks should trigger near-real-time synchronization for inventory, product, order, fulfillment, refund, cancellation, and uninstall events. Every delivery must pass HMAC verification and deduplication using the Shopify webhook ID. Webhooks are not an authoritative event log because delivery is not guaranteed or ordered. Periodic reconciliation jobs must compare Shopify with the latest OaaS snapshot and repair missed or out-of-order changes.

The connector must retain the Shopify shop ID, Shopify global IDs, source timestamps, import cursor, run ID, raw event reference, normalization warnings, and deduplication key. SKU and variant ambiguity, multi-location inventory, returns, edits, and fulfillment-channel differences must produce reviewable data-quality states rather than silently changing a plan.

Shopify write-back for inventory, prices, orders, or fulfillment operations stays out of the first release. OaaS should first measure recommendations against actual sales, refunds, stockouts, cash pressure, waste, and merchant overrides.

References: [Shopify authentication](https://shopify.dev/docs/apps/build/authentication-authorization), [Shopify webhooks](https://shopify.dev/docs/apps/build/webhooks), [Shopify API limits](https://shopify.dev/docs/api/usage/limits), and [REST Admin API status](https://shopify.dev/docs/api/admin-rest/latest).

## Google Sheets integration

Google Sheets should be an operational input and review surface, not the system of record. OaaS should support a selected workbook with fixed tabs or named ranges for supplier terms, cash budgets, manual overrides, and exported recommendations. The canonical database remains authoritative for normalized facts, snapshots, plans, approvals, and audit history.

The first connector should:

1. Connect one workbook per tenant with per-file OAuth access and the narrowest practical scope.
2. Validate headers, types, currencies, dates, units, duplicate keys, and required fields before staging rows.
3. Upsert only valid rows with a source file ID, revision or read timestamp, row fingerprint, and import-run ID.
4. Preserve rejected rows with human-readable reasons and never replace a valid canonical row with an invalid edit.
5. Export plan results to a run-specific sheet or protected output range. Approval remains in OaaS.
6. Batch requests, handle quota responses, and use truncated exponential backoff.

The first acceptance test is an idempotent round trip: importing the same unchanged workbook twice creates one logical snapshot, while a changed row creates a new revision and audit entry.

References: [Google Sheets scopes](https://developers.google.com/workspace/sheets/api/scopes) and [Sheets API usage limits](https://developers.google.com/workspace/sheets/api/limits).

## Amazon Seller Partner API integration

Amazon integration should target the [Selling Partner API](https://developer-docs.amazon.com/sp-api/) through an adapter that maps marketplace facts into the same canonical product, location, inventory, order, price, and fulfillment contracts used by other connectors. Seller workflows come first. Vendor workflows remain a separate adapter boundary.

The initial data flow is read-only:

| OaaS need | SP-API surface | Initial use |
| --- | --- | --- |
| Catalog and listing identity | Catalog Items, Product Type Definitions, Listings Items | Map SKU, ASIN, marketplace, condition, and attributes |
| Marketplace demand | Orders API and Reports API | Import order lines, status, fulfillment channel, and history |
| FBA and marketplace stock | FBA Inventory API and Reports API | Import available, inbound, reserved, and aged inventory where permitted |
| Price context | Product Pricing API | Store observed price inputs without writing prices |
| Incremental changes | Notifications API | Replace polling where supported |
| Future write-back | Feeds, Listings Items, Fulfillment Inbound | Keep behind approval and feature flags |

The connector must store refresh tokens encrypted, track authorization expiry, request only the roles needed for the selected read-only workflows, and avoid restricted personal data in the first release. Workers should use cursors, an outbox, idempotency keys, retry classification, rate-limit handling, and reconciliation reports.

Amazon write-back should wait until approval, audit, rollback, permissions, and shadow-mode controls are production-tested.

References: [SP-API onboarding](https://developer-docs.amazon.com/sp-api/docs/onboarding-overview), [authorization](https://developer-docs.amazon.com/sp-api/docs/authorizing-selling-partner-api-applications), and [roles](https://developer-docs.amazon.com/sp-api/docs/roles-in-the-selling-partner-api).

## Commercial validation

The first commercial test is not solver accuracy. It is whether the plan changes a recurring merchant decision and creates measurable economic value.

Recruit a small pilot group and record a baseline for:

- stockout frequency and lost sales;
- aged or excess inventory;
- gross-margin leakage;
- cash shortfall frequency;
- time spent preparing weekly purchases;
- planner overrides and reasons;
- actual outcomes versus the recommended plan.

A pilot should compare OaaS with the merchant's current process and a simple reorder-point baseline. The product should earn a paid continuation when it reduces avoidable cash pressure, improves service at the same cash level, reduces waste, or saves planning time.

The initial pricing hypothesis should be tied to planning scope, such as SKU-location count, planning runs, or managed cash horizon. Do not meter core solver access so narrowly that a pilot cannot experience the product's value. Revisit pricing after measuring customer value and support cost.

## First-pilot non-goals

- automatic purchase-order or marketplace write-back;
- multi-echelon network optimization;
- bundling and substitution optimization;
- a TimesFM or other covariate-heavy forecast dependency before backtests justify it;
- a scenario-expanded master when compact option attributes are sufficient;
- a broad marketplace catalog before one canonical import contract works;
- replacing merchant approval with autonomous execution;
- building a generic analytics dashboard before the replenishment workflow is used.

## Acceptance metrics

A pilot is ready for paid continuation when it meets agreed thresholds for:

- plan reproducibility from an input hash and model version;
- zero silent recommendations after connector or solver failure;
- idempotent imports and exports;
- measurable reduction in planner time;
- measurable improvement against the merchant baseline on cash, service, waste, margin, or stockouts;
- explicit explanations for selected and rejected actions;
- approval and override history for every executed recommendation.

The thresholds should be set with pilot merchants before outcome measurement begins. The product should report trade-offs when no plan dominates the baseline.

## Immediate backlog

1. Harden `ScenarioSet` and related numerical contracts.
2. Add the end-to-end engine example and the engine-purity test.
3. Define canonical import schemas and rejected-row contracts. **In progress:** the CSV adapter validates headers, dates, booleans, numeric contracts, and extra fields while preserving row-level errors.
4. Build a CSV-first pilot import and plan export with persisted import runs and rejected-row review.
5. Add planning-run persistence and the approval action queue.
6. Run backtests and shadow-mode evaluation against merchant baselines.
7. Add Shopify read-only synchronization after the CSV workflow and canonical contracts are stable.
8. Add Google Sheets after the CSV workflow is stable, using it for supplier terms, budgets, overrides, mappings, and review.
9. Add Amazon SP-API read-only synchronization after canonical marketplace contracts are stable.

## Development commands

From the repository root:

```bash
uv sync --all-packages --all-extras
```

For a generated local Docker Compose deployment, run Compose from the repository root rather than
from `backend/`:

```bash
docker compose up -d
```

Run the pure engine suite:

```bash
cd backend
uv run --no-sync pytest tests/unit/engine -q --cov=src/engine --cov-report=term-missing --cov-fail-under=100
```

Run the canonical import boundary tests:

```bash
cd backend
uv run --no-sync pytest tests/unit/modules/ingest -q
```

Run the full backend suite when database and service dependencies are available:

```bash
cd backend
uv run --no-sync pytest
```

The numerical engine should remain importable without FastAPI, SQLAlchemy, Redis, Docker, or a provider SDK. Application routes and connector workers belong outside `backend/src/engine`.

## Repository layout

```text
OaaS/
├── backend/
│   ├── src/engine/       # framework-independent numerical kernel
│   ├── src/interfaces/   # application interfaces
│   ├── src/infrastructure/
│   ├── src/modules/      # application features
│   └── tests/
├── cli/                  # operator and developer CLI
├── tools/                # repository checks and removal drills
└── docs/                 # project documentation
```

## License and upstream foundation

OaaS currently uses the repository's existing license and dependency configuration. The application layer began from a FastAPI foundation, but the product direction, numerical engine, and merchant workflow described here are OaaS-specific.
