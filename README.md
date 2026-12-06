# Autonomous ML Research Lab

**A bounded ML experimentation system that turns comparative research questions and YAML configs into deterministic, MLflow-tracked experiments behind a typed MCP tool boundary.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Tests: 96 passed](https://img.shields.io/badge/tests-96%20passed-brightgreen.svg)](tests/)
[![CI Workflow](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Autonomous ML Research Lab separates experiment planning from numerical computation: orchestration decides *what* to run using rule-based planning and hard execution budgets, while isolated Python modules execute all splitting, preprocessing, training, evaluation, and latency profiling and record parent/child lineage in MLflow.

**What is implemented across four packages:**
- **Orchestrator ([orchestrator/](orchestrator/)):** Rule-based `ResearchPlanner`, `BudgetConfig` guardrails, and an `EvidenceComparator` that traces every reported metric to a verified `ToolCallRecord` (marking missing values `UNAVAILABLE`).
- **MCP Boundary ([mcp_servers/](mcp_servers/)):** Official Python MCP SDK server exposing 8 typed tools with `READ_ONLY` / `SAFE_WRITE` permission checks, path-traversal guards, and redacted JSONL audit logs.
- **Deterministic ML & Lineage ([ml/](ml/)):** Leak-free `ColumnTransformer` pipelines, 4 binary classifiers (`logistic_regression`, `random_forest`, `xgboost`, `torch_mlp`), nanosecond latency benchmarks, SHA-256 fingerprints, and optional MLflow parent/child tracking.
- **Model Serving ([api/](api/)):** FastAPI inference service whose `ModelLoader` resolves a child run's `parent_run_id` to load the exact training-time preprocessor alongside model weights.

**Jump to:** [How It Works](#how-it-works) · [Key Capabilities](#key-capabilities) · [Architecture](#technical-architecture) · [Getting Started](#getting-started) · [Limitations](#current-limitations-and-future-work)

---

## Why This Project?

Translating a machine learning research question into trustworthy results involves repetitive, error-prone engineering work: splitting data without leakage, keeping preprocessing identical across candidate models, logging exact configurations and random seeds, comparing metrics consistently, and ensuring production inference uses the exact training-time feature transforms.

When orchestration or agents are bolted onto ad-hoc scripts, four failure modes show up quickly:
- **Unverified or fabricated metrics:** Summarizers or agents misread logs, compute deltas incorrectly, or fill missing results with plausible numbers.
- **Silent data leakage:** Scalers or imputers are fit on the full dataset before splitting, or candidate models are compared on different partitions.
- **Lost provenance:** Experiment runs lack dataset hashes, split checksums, config hashes, or code versions, making results impossible to audit.
- **Training/serving skew:** Inference APIs re-implement preprocessing separately from training artifacts.

### Automation vs. Human Involvement

| Automated by the System | Still Requires Human Involvement |
| :--- | :--- |
| Parsing supported comparative questions into structured `ResearchPlan` steps and hypotheses | Formulating the research question or authoring YAML experiment configs |
| Deterministic stratified/random splitting with SHA-256 partition hashes | Providing custom `.csv` / `.parquet` paths and target columns when not using built-in `breast_cancer` |
| Leak-free `ColumnTransformer` fitting strictly on training splits | Tuning hyperparameters beyond defaults or running multi-seed significance studies |
| Training and evaluating 4 model families (`logistic_regression`, `random_forest`, `xgboost`, `torch_mlp`) | Approving and promoting a trained `run_id` into `configs/serving_config.yaml` for API serving |
| Nanosecond-resolution inference latency benchmarking and MLflow parent/child logging | Extending schemas or task types beyond tabular binary classification |
| Pairwise metric comparison and hypothesis evaluation strictly from verified `ToolCallRecord` outputs | Reviewing methodological boundaries and domain validity of findings |

---

## How It Works

The system exposes two execution paths over the same deterministic ML engine (`ml/`) and MLflow tracking store:

1. **Orchestrated research workflow (`ResearchOrchestrator`):** Parses a comparative question into a `ResearchPlan`, verifies tool availability, executes steps sequentially through `MCPToolClient` -> `MCPServer` under `BudgetConfig` limits, and synthesizes a `ResearchResult` via `EvidenceComparator`. Each `train_model` tool call invokes `ml.train_model()`, producing a parent/child MLflow run pair for that candidate.
2. **Batch config and serving workflow (`ml.cli` + `api.server`):** Runs a multi-model YAML experiment suite (`execute_experiment`) under **one shared parent MLflow run** with nested child runs per model, saves `experiments/results/<experiment_id>.json`, and lets `api.server` serve any chosen child `run_id` via FastAPI.

### Step-by-Step Orchestration Flow

1. **Plan generation:** `ResearchPlanner.plan(question)` matches candidate model aliases, dataset, primary metric, optional latency metric, hypotheses, and ordered `ExperimentStep` items.
2. **Tool & budget checks:** `ResearchOrchestrator.run(question)` validates required tools via `MCPToolClient.list_available_tools()` and checks `ResearchState.is_budget_exceeded(BudgetConfig)` before each step.
3. **Controlled MCP boundary:** `MCPToolClient` checks `PermissionRegistry` and dispatches `server.call_tool()`. Tool wrappers in `mcp_servers/ml_server/tools.py` enforce permissions, reject `..` path traversal, validate arguments, and append sanitized `AuditRecord` entries to `logs/mcp_audit.jsonl`.
4. **Deterministic execution & tracking:** `ml/` fingerprints the dataset, creates deterministic splits, fits preprocessing strictly on training data, trains and evaluates the candidate model, benchmarks latency, and optionally logs parent/child runs through `MLflowTracker`.
5. **Zero-hallucination synthesis:** `EvidenceComparator` extracts metrics exclusively from successful `ToolCallRecord` outputs, attaches a `ProvenanceRef` (`tool_name`, `call_id`, `run_id`, `property_path`, `timestamp`) to each `EvidenceClaim`, computes deltas in Python, evaluates hypotheses, and marks uncollected metrics `UNAVAILABLE`.
6. **Lineage-aware serving (HTTP path):** `InferenceService` initializes from `configs/serving_config.yaml`, using `ModelLoader` to resolve `parent_run_id` and pair the parent's `preprocessing/pipeline.joblib` with the child model weights.

### Architecture Diagram

```mermaid
flowchart LR
    subgraph OrchLayer["1. Research Orchestration (orchestrator/)"]
        Q["Research Question"] --> Plan["ResearchPlanner\n(rule-based)"]
        Plan --> Orch["ResearchOrchestrator\n& ResearchState"]
        Orch -->|Budget & Tool Check| Client["MCPToolClient"]
        Orch --> Comp["EvidenceComparator\n-> ResearchResult"]
    end

    subgraph MCPLayer["2. MCP Boundary (mcp_servers/)"]
        Client --> Perms["PermissionRegistry\nREAD_ONLY / SAFE_WRITE"]
        Perms --> Server["MCPServer: autonomous-ml-lab\n8 Typed Tools"]
        Server --> Audit["AuditLogger\nlogs/mcp_audit.jsonl"]
    end

    subgraph MLLayer["3. Deterministic Engine & Tracking (ml/)"]
        YAML["YAML Config\nml.cli"] --> Runner["ml.runner\nData -> Split -> Prep -> Train -> Eval"]
        Server -->|inspect / split / train| Runner
        Runner -->|Optional Observer| MLflow["MLflow Parent/Child Runs\npipeline.joblib + weights + hashes"]
        Server -->|evaluate / lineage / latency| MLflow
    end

    subgraph ServingLayer["4. Serving (api/)"]
        HTTP["HTTP Client"] --> FastAPI["FastAPI: api.server\n/health, /predict, /v1/models/current"]
        FastAPI --> Loader["ModelLoader\nChild Weights + Parent Preprocessor"]
        Server -->|predict| Loader
        Loader --> MLflow
    end
```

---

## Key Capabilities

### 1. Bounded Research Orchestration & Zero-Hallucination Comparison
- **What it does:** Converts supported comparative questions into typed `ResearchPlan` objects, executes tool calls within hard budget caps, and returns structured `ResearchResult` reports with provenance references and explicit limitations.
- **How it works:** `ResearchOrchestrator` halts with `BUDGET_EXHAUSTED` if `max_tool_calls` (`15`), `max_iterations` (`10`), or `max_failed_tool_calls` (`3`) is reached. `EvidenceComparator` reads values strictly from recorded `ToolCallRecord` outputs, computes pairwise deltas (`value_b - value_a`) in Python, and marks uncollected metrics as `UNAVAILABLE`.
- **Why it matters:** Prevents runaway tool loops and guarantees that reported numbers come from executed code rather than ungrounded text generation.

### 2. Deterministic, Leak-Free ML Execution Engine
- **What it does:** Runs reproducible binary classification experiments across Logistic Regression, Random Forest, XGBoost, and a PyTorch Tabular MLP, decoupled from MLflow and orchestration code.
- **How it works:** `ml/datasets/loader.py` hashes schema, values, and index into `fingerprint_sha256`; `ml/preprocessing/splitters.py` sorts indices, asserts zero overlap, and hashes each partition (`train_sha256`, `val_sha256`, `test_sha256`); `ml/preprocessing/pipeline.py` fits imputers, scalers, and encoders solely on `train_df`. `ExperimentExecution` keeps live fitted model objects separate from JSON-safe `ExperimentResult` data, and `TorchMLPModel` handles single-sample inputs and drops trailing 1-sample batches (`len % batch_size == 1`) to prevent `BatchNorm1d` failures.
- **Why it matters:** Eliminates train/test leakage, non-deterministic threading (`n_jobs=1` for RF/XGBoost), and serialization leaks of live model objects into JSON or MCP outputs.

### 3. MCP Tool Isolation, Permissions & Audit Logging
- **What it does:** Exposes 8 typed deterministic tools via `MCPServer("autonomous-ml-lab")` with strict schema validation, three-tier access control, and persistent JSONL audit logs.
- **How it works:** `mcp_tool_wrapper` registers each tool as `READ_ONLY` or `SAFE_WRITE` in `PermissionRegistry`, blocks all `HIGH_RISK` tools (`has_high_risk_tools() == False`), rejects `..` path traversal and extra Pydantic fields (`extra="forbid"`), and redacts sensitive keys (`token`, `secret`, `password`, `key`, `auth`, `credential`) before writing `AuditRecord` entries to `logs/mcp_audit.jsonl`.
- **Why it matters:** Avoids `eval()`/`exec()` and shell execution while giving external or internal callers an auditable, least-privilege interface.

### 4. Parent/Child MLflow Lineage & Lineage-Aware Serving
- **What it does:** Separates experiment-level preprocessing artifacts from per-model weights in MLflow and reconstructs the exact training-time feature pipeline at serving time.
- **How it works:** `MLflowTracker` logs `preprocessing/pipeline.joblib`, `config_hash_sha256`, `dataset_fingerprint`, split hashes, and `git_commit` on a parent run, and links nested child runs via `parent_run_id`. `ModelLoader` reads the child run's `parent_run_id`, downloads the parent's `pipeline.joblib`, and pairs it with the model in `InferencePipeline`, while `api/schemas.py` rejects missing, extra, or non-finite (`NaN`, `Inf`) inputs with HTTP `422`.
- **Why it matters:** Prevents training/serving preprocessing skew without duplicating transformer artifacts across candidate model runs.

---

## Technical Architecture

| Component | Responsibility | Implementation |
| :--- | :--- | :--- |
| **Research Orchestrator** | Coordinates planning, tool availability checks, budget enforcement, step execution, and evidence synthesis | [orchestrator/orchestrator.py](orchestrator/orchestrator.py) |
| **Research Planner** | Rule-based parser translating comparative questions into candidate models, hypotheses, and ordered `ExperimentStep` lists | [orchestrator/planner.py](orchestrator/planner.py) |
| **State & Budgets** | Tracks `ResearchStatus`, `ToolCallRecord` history, run IDs, and `BudgetConfig` thresholds | [orchestrator/state.py](orchestrator/state.py) |
| **Evidence Comparator** | Extracts verified metrics from `ToolCallRecord` entries, computes deltas, and evaluates hypotheses | [orchestrator/comparator.py](orchestrator/comparator.py) |
| **MCP Client Adapter** | Connects orchestrator to `MCPServer` over the MCP tool interface with caller-tier checks | [orchestrator/client.py](orchestrator/client.py) |
| **ML MCP Server & Tools** | Registers 8 typed deterministic tools (`inspect_dataset`, `create_split`, `train_model`, `evaluate_model`, `measure_inference_latency`, `get_experiment_result`, `get_model_lineage`, `predict`) and runs over `stdio` | [mcp_servers/ml_server/server.py](mcp_servers/ml_server/server.py), [mcp_servers/ml_server/tools.py](mcp_servers/ml_server/tools.py) |
| **Research MCP Server** | Placeholder MCP server currently exposing only `ping_research` | [mcp_servers/research_server/server.py](mcp_servers/research_server/server.py) |
| **MCP Security & Audit** | Three-tier `PermissionRegistry`, structured `MCPToolError` hierarchy, Pydantic I/O schemas, and JSONL `AuditLogger` with redaction | [mcp_servers/common/permissions.py](mcp_servers/common/permissions.py), [mcp_servers/common/audit.py](mcp_servers/common/audit.py), [mcp_servers/common/errors.py](mcp_servers/common/errors.py), [mcp_servers/common/schemas.py](mcp_servers/common/schemas.py) |
| **Deterministic ML Runner & CLI** | Executes `ExperimentConfig` suites, isolates live model objects in `ExperimentExecution`, writes JSON results, and provides `ml.cli` | [ml/runner.py](ml/runner.py), [ml/cli.py](ml/cli.py), [ml/config.py](ml/config.py) |
| **Datasets & Preprocessing** | Loads `breast_cancer` or local CSV/Parquet, computes SHA-256 fingerprints, profiles data, splits deterministically, and fits leak-free transformers | [ml/datasets/loader.py](ml/datasets/loader.py), [ml/datasets/profiler.py](ml/datasets/profiler.py), [ml/preprocessing/splitters.py](ml/preprocessing/splitters.py), [ml/preprocessing/pipeline.py](ml/preprocessing/pipeline.py) |
| **Models & Evaluation** | Unified `BaseModel` wrappers (`logistic_regression`, `random_forest`, `xgboost`, `torch_mlp`), binary classification metrics, and nanosecond latency profiler | [ml/models/base.py](ml/models/base.py), [ml/evaluation/metrics.py](ml/evaluation/metrics.py), [ml/evaluation/latency.py](ml/evaluation/latency.py) |
| **MLflow Observer Adapter** | Logs parent experiment runs and nested child model runs without modifying ML computation | [ml/tracking/mlflow_tracker.py](ml/tracking/mlflow_tracker.py) |
| **FastAPI Serving Layer** | Resolves child + parent MLflow artifacts via `ModelLoader`, validates 30-feature payloads, and exposes `/health`, `/v1/models/current`, and `/predict` | [api/server.py](api/server.py), [api/service.py](api/service.py), [api/loader.py](api/loader.py), [api/schemas.py](api/schemas.py), [api/config.py](api/config.py) |

### MCP Tool Inventory

| Tool | Permission Tier | Purpose |
| :--- | :--- | :--- |
| `inspect_dataset` | `READ_ONLY` | Profiles row/column counts, missing values, class balance, high correlations, and SHA-256 fingerprint |
| `create_split` | `SAFE_WRITE` | Generates deterministic train/val/test partitions and returns partition SHA-256 checksums |
| `train_model` | `SAFE_WRITE` | Trains a single model via `ml.train_model()`, benchmarks latency, and logs to MLflow |
| `evaluate_model` | `READ_ONLY` | Fetches stored metrics/confusion matrix from an MLflow run ID or computes metrics on raw `y_true`/`y_pred`/`y_prob` |
| `measure_inference_latency` | `READ_ONLY` | Loads a tracked MLflow model artifact and benchmarks p50/p90/p95/p99 latency across batch sizes |
| `get_experiment_result` | `READ_ONLY` | Loads a full `ExperimentResult` JSON from `experiments/results/` or MLflow `results.json` |
| `get_model_lineage` | `READ_ONLY` | Resolves a child `run_id` to `parent_run_id`, `config_hash_sha256`, `dataset_fingerprint`, split hashes, and `git_commit` |
| `predict` | `READ_ONLY` | Validates 30 Breast Cancer features and runs `ModelLoader` inference using the parent preprocessor |

---

## Technology Stack

Verified from [pyproject.toml](pyproject.toml) and [.github/workflows/ci.yml](.github/workflows/ci.yml):

- **Language & Build:** Python `>=3.11`, Hatchling (`pyproject.toml`)
- **ML & Numerical Computing:** `numpy>=1.26.0`, `pandas>=2.2.0`, `scikit-learn>=1.4.0`, `scipy>=1.12.0`, `xgboost>=2.0.0`, `torch>=2.2.0`
- **Experiment Tracking:** `mlflow>=2.10.0` (SQLite backend by default via `sqlite:///mlflow.db`, or local file store)
- **API & Validation:** `fastapi>=0.110.0`, `uvicorn>=0.28.0`, `pydantic>=2.7.0`, `pyyaml>=6.0.1`
- **Protocol & Async:** `mcp>=1.0.0` (official Model Context Protocol Python SDK), `anyio>=4.0.0`
- **Logging & Observability:** Python standard `logging`, JSONL audit logging (`logs/mcp_audit.jsonl`), `structlog>=24.1.0` (declared in `pyproject.toml`)
- **Testing & CI:** `pytest>=8.0.0`, `httpx>=0.27.0`, GitHub Actions (`.github/workflows/ci.yml`)

---

## Getting Started

### Prerequisites
- Python `3.11+`
- `pip`
- `git` (optional; used by `ml/runner.py` to record `git_commit` in experiment metadata, falling back to `"untracked"` if unavailable)

### Installation

```bash
git clone https://github.com/mannatgoyal/auto_research_lab.git
cd auto_research_lab
```

Create and activate a virtual environment:

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies (including dev dependencies `pytest` and `httpx`):

```bash
pip install --upgrade pip
pip install -e ".[dev]"
```

> **Optional CPU-only PyTorch install:** On Linux CI or CPU-only machines, install CPU wheels before `pip install -e ".[dev]"` as shown in [.github/workflows/ci.yml](.github/workflows/ci.yml):
> `pip install torch --index-url https://download.pytorch.org/whl/cpu`

### Environment Configuration
- **No external API keys or `.env` files are required.** All planning, ML execution, MCP tools, and tracking run locally without external LLM APIs.
- **Optional environment variables:**
  - `SERVING_CONFIG_PATH`: Path to the serving YAML config read by `api/server.py` on startup (defaults to `configs/serving_config.yaml`).
  - `MLFLOW_ALLOW_FILE_STORE`: Automatically set to `"true"` by `ml/tracking/mlflow_tracker.py`, `api/loader.py`, and `mcp_servers/ml_server/tools.py` for MLflow 3.x file-store compatibility.

> **Verification status of commands below:** `pytest` (all 96 unit and integration tests) and CLI argument parsing (`python -m ml.cli --help` and `python -m api.server --help`) were executed and verified directly against this repository. Fresh `pip install -e ".[dev]"` in a clean virtual environment and standalone launches of `ml.cli`, `mlflow ui`, `api.server`, `mcp_servers.ml_server.server`, and the `ResearchOrchestrator` snippet were not run as separate live processes here; their underlying code paths are covered by the test suite.

### 1. Run the Test Suite

```bash
pytest -v
```

### 2. Run a Deterministic Experiment via CLI

Run completely offline with MLflow disabled:

```bash
python -m ml.cli --config configs/example_experiment.yaml --no-tracking
```

Or run with local SQLite MLflow tracking enabled (records parent/child runs to `mlflow.db` and writes JSON output to `experiments/results/`):

```bash
python -m ml.cli --config configs/example_experiment.yaml --tracking-uri sqlite:///mlflow.db --experiment-name tabular_benchmark
```

Inspect logged parent/child runs in the MLflow UI:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 3. Start the FastAPI Model Serving Server

Because `mlflow.db` is gitignored, first run an experiment with tracking enabled (step 2 above) and copy one of the generated **child** `run_id` values into `configs/serving_config.yaml` (replacing the placeholder `run_id`):

```yaml
serving:
  model_source: "mlflow"
  tracking_uri: "sqlite:///mlflow.db"
  run_id: "<your-child-run-id>"
  host: "127.0.0.1"
  port: 8000
  service_name: "breast-cancer-diagnostic-service"
```

Then start the server:

```bash
python -m api.server --config configs/serving_config.yaml
```

If `configs/serving_config.yaml` is missing or points to a non-existent `run_id`, the server starts in a degraded (unloaded) state and `/health` and `/predict` return HTTP `503`. When loaded, interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`, and endpoints are:
- `GET /health`
- `GET /v1/models/current`
- `POST /predict` (accepts `{"features": {...}}` or a flat 30-feature JSON object)

### 4. Start the MCP Server

Launch the ML MCP server over `stdio` for external MCP clients:

```bash
python -m mcp_servers.ml_server.server
```

### 5. Run the Research Orchestrator Programmatically

`ResearchOrchestrator` currently exposes a Python async API (`orchestrator/orchestrator.py`):

```python
import asyncio
from orchestrator import ResearchOrchestrator

async def main():
    orchestrator = ResearchOrchestrator()
    question = (
        "Compare logistic regression and random forest on the breast cancer dataset "
        "and determine which model has better balanced accuracy while also considering inference latency."
    )
    result = await orchestrator.run(question)
    print("Status:", result.status)
    print("Conclusion:", result.conclusion)
    for comp in result.comparisons:
        print(comp.metric_name, "-> winner:", comp.superior_model, "delta:", comp.delta)

if __name__ == "__main__":
    asyncio.run(main())
```

---

## Example Workflow

When the question from [tests/integration/test_orchestrator_end_to_end.py](tests/integration/test_orchestrator_end_to_end.py) is passed to `ResearchOrchestrator.run()`:

> *"Compare logistic regression and random forest on the breast cancer dataset and determine which model has better balanced accuracy while also considering inference latency."*

1. **`ResearchPlanner.plan()`** identifies:
   - `dataset_name = "breast_cancer"`
   - `candidate_models = ["logistic_regression", "random_forest"]`
   - `primary_metric = "balanced_accuracy"`, `secondary_metric = "p95_latency_ms"`
   - `H1`: `random_forest achieves higher balanced_accuracy than logistic_regression.` (`comparator=">"`)
   - `H2`: `logistic_regression exhibits lower p95_latency_ms (faster inference) than random_forest.` (`comparator="<"`)
   - 6 ordered `ExperimentStep` items: `inspect_dataset` -> `create_split` -> `train_model(logistic_regression)` -> `train_model(random_forest)` -> `measure_inference_latency(logistic_regression)` -> `measure_inference_latency(random_forest)`.
2. **`ResearchOrchestrator`** verifies tool availability via `MCPToolClient.list_available_tools()`, executes each step within `BudgetConfig` (`max_tool_calls=15`, `max_iterations=10`, `max_failed_tool_calls=3`), and binds each `train_model` step's returned `child_run_id` into the subsequent `measure_inference_latency` call.
3. **`EvidenceComparator`** builds verified `EvidenceClaim` records pointing to the exact `call_id`, MLflow `run_id`, and `property_path` (`test_metrics.balanced_accuracy` and `benchmarks[0].p95_latency_ms`), computes `delta = value_b - value_a` in Python, evaluates `H1` and `H2` against the observed values, and attaches methodological limitations (single seed `42`, default hyperparameters, partition-specific scope) to the returned `ResearchResult`.

Similarly, [configs/example_experiment.yaml](configs/example_experiment.yaml) defines a ready-to-run 4-model benchmark (`logistic_regression`, `random_forest`, `xgboost`, `torch_mlp`) on `breast_cancer` with stratified 70/10/20 splitting (`test_size: 0.2`, `val_size: 0.1`, `seed: 42`), median numeric imputation, standard scaling, and latency benchmarking across batch sizes `[1, 16]`.

---

## Experiment Tracking and Evaluation

### Evaluation & Latency Methodology
- **Classification metrics** (`ml/evaluation/metrics.py`): Computes `accuracy`, `balanced_accuracy`, `precision_binary`, `recall_binary`, `f1_binary`, `f1_macro`, `f1_weighted`, `roc_auc`, `pr_auc`, `log_loss_val`, and a 2x2 confusion matrix (`TN`, `FP`, `FN`, `TP`) across train, validation (when `val_size > 0`), and test partitions.
- **Latency microbenchmarking** (`ml/evaluation/latency.py`): Runs configurable `warmup_iterations`, invokes `gc.collect()` and `gc.disable()` during timed loops, measures per-iteration inference with `time.perf_counter_ns()` (with CUDA synchronization when `device="cuda"` and GPU is available), and reports `mean`, `p50`, `p90`, `p95`, `p99`, `min`, `max` (ms) and throughput (`samples/sec` / QPS).

### MLflow Parent/Child Tracking Schema
When tracking is enabled (`MLflowTracker` in [ml/tracking/mlflow_tracker.py](ml/tracking/mlflow_tracker.py)):
- **Parent Run (`run_type=experiment_parent`):**
  - **Tags:** `experiment_id`, `config_hash_sha256`, `dataset_fingerprint`, `git_commit`, `python_version`, `platform`
  - **Params:** dataset stats, `split_strategy`, `split_seed`, partition row counts, `train_sha256`, `val_sha256`, `test_sha256`, preprocessing settings
  - **Artifacts:** `results.json`, `dataset_metadata.json`, `split_metadata.json`, `preprocessing_metadata.json`, `environment.json`, and `preprocessing/pipeline.joblib`
- **Child Runs (`run_type=model_child`, one per candidate model):**
  - **Tags:** `parent_run_id`, `model_name`, `config_hash_sha256`, `dataset_fingerprint`, `train_sha256`, `test_sha256`, `git_commit`
  - **Params:** `model_type`, `seed`, and `hp_*` hyperparameters
  - **Metrics:** `train_*`, `val_*`, `test_*`, `training_duration_seconds`, and `latency_b{batch_size}_*` percentiles/throughput
  - **Artifacts:** `model_metadata.json` (including train/test confusion matrices), MLflow native flavor artifact (`mlflow.sklearn`, `mlflow.xgboost`, `mlflow.pytorch`), and portable binary under `model/` (`model.joblib`, `model.json`, or `model_weights.pt`)

---

## Project Structure

```text
auto_research_lab/
├── api/                         # FastAPI production serving layer
│   ├── config.py                # ServingConfig YAML/Pydantic loader
│   ├── loader.py                # ModelLoader & InferencePipeline (resolves child + parent MLflow runs)
│   ├── schemas.py               # Strict 30-feature BreastCancerFeatures & API schemas
│   ├── server.py                # FastAPI app (/health, /v1/models/current, /predict) & CLI
│   └── service.py               # InferenceService lifecycle & server-side latency timing
├── configs/                     # Reference YAML configurations
│   ├── example_experiment.yaml  # 4-model tabular benchmark config
│   └── serving_config.yaml      # Serving config (update run_id from local MLflow store)
├── docs/                        # Detailed architecture & design rationale docs
│   ├── architecture.md
│   └── design-decisions.md
├── experiments/results/         # Output directory for JSON ExperimentResult files (gitignored)
├── logs/                        # Output directory for mcp_audit.jsonl (gitignored)
├── mcp_servers/                 # Model Context Protocol boundary
│   ├── common/                  # Permissions, audit logger, structured errors, Pydantic schemas
│   ├── ml_server/               # MCPServer("autonomous-ml-lab") exposing 8 deterministic tools
│   └── research_server/         # Placeholder MCP server (ping_research only)
├── ml/                          # Standalone deterministic ML engine & MLflow observer
│   ├── datasets/                # Dataset loader (breast_cancer, CSV/Parquet) & profiler
│   ├── evaluation/              # Binary classification metrics & nanosecond latency profiler
│   ├── models/                  # LogisticRegression, RandomForest, XGBoost, PyTorch MLP wrappers
│   ├── preprocessing/           # Deterministic splitters & leak-free ColumnTransformer pipeline
│   ├── tracking/                # Optional MLflowTracker observer adapter
│   ├── cli.py                   # CLI runner (`python -m ml.cli`)
│   ├── config.py                # ExperimentConfig & sub-schemas
│   └── runner.py                # execute_experiment(), run_experiment(), train_model()
├── orchestrator/                # Bounded research orchestration layer
│   ├── client.py                # MCPToolClient wrapper around MCPServer
│   ├── comparator.py            # EvidenceComparator enforcing zero-hallucination provenance
│   ├── orchestrator.py          # ResearchOrchestrator state & execution loop
│   ├── planner.py               # Rule-based ResearchPlanner
│   ├── schemas.py               # ResearchPlan, Hypothesis, EvidenceClaim, ResearchResult
│   └── state.py                 # ResearchState, ToolCallRecord, BudgetConfig
├── tests/                       # Unit and integration test suites
│   ├── integration/             # Pipeline, lineage, MCP tools, serving API, end-to-end orchestrator
│   └── unit/                    # Config, loader, metrics, latency, permissions, audit, planner, state
├── .github/workflows/ci.yml     # GitHub Actions pytest workflow (Python 3.11)
└── pyproject.toml               # Package metadata and dependencies
```

---

## Current Limitations and Future Work

### Implemented Scope & Known Limitations
- **Heuristic (non-LLM) planner:** `ResearchPlanner` uses deterministic keyword/regex matching over fixed model aliases (`logistic_regression`, `random_forest`, `xgboost`, `torch_mlp`) and metrics (`balanced_accuracy`, `f1_binary`, `accuracy`, `p95_latency_ms`). No LLM client is integrated yet.
- **Dataset & serving schema coupling:** While `ml/datasets/loader.py` can load local `.csv` and `.parquet` files given a `target_column`, `ResearchPlanner` only detects `"breast_cancer"`, and `api/schemas.py` (`BreastCancerFeatures`) plus the `predict` MCP tool strictly validate the 30 UCI Breast Cancer features and `{0: "malignant", 1: "benign"}` labels.
- **Binary classification only:** `ml/evaluation/metrics.py` and `TorchMLPModel` target binary classification (`0`/`1`).
- **Pairwise, single-seed orchestration:** `EvidenceComparator.compare_models()` compares only the first two candidate models (`candidate_models[0]` vs `candidate_models[1]`), and orchestrated `train_model` runs use default hyperparameters on a single seed (`42`) without cross-validation or statistical significance tests.
- **Torch MLP serving loader mismatch (Strategy A vs. Strategy B):** In [api/loader.py](api/loader.py), Strategy A for `torch_mlp` loads `model/model_weights.pt` into a `TabularMLPNetwork` configured with `hidden_dims=[64, 32]` and expects `net.0.weight` / 1-logit sigmoid output, whereas [ml/models/torch_mlp.py](ml/models/torch_mlp.py) defines `self.network` (`network.0.weight`) with `num_classes=2`. Strategy B falls back to `mlflow.pytorch.load_model`, and the serving integration tests verify `ModelLoader` and `/predict` with `logistic_regression`.
- **Timeout field not enforced in budget check:** `BudgetConfig` defines `timeout_seconds` (default `300.0`), but `ResearchState.is_budget_exceeded()` currently enforces `max_tool_calls`, `max_iterations`, and `max_failed_tool_calls` only.
- **Placeholder research MCP server:** `mcp_servers/research_server` currently implements only `ping_research`; literature search and external research tools are not implemented.
- **Programmatic orchestrator & local execution:** `ResearchOrchestrator` has no CLI or HTTP endpoint yet; `MCPToolClient` invokes `MCPServer` in-process by default (though `mcp_servers/ml_server/server.py` supports `stdio`), and all training/benchmarking runs single-node locally.

### Planned Future Work
- LLM-assisted research planning and hypothesis refinement bounded by the same `EvidenceComparator` and `BudgetConfig` guardrails.
- Multi-seed / cross-validation evaluation and statistical significance testing.
- Dynamic feature-schema serving and multi-class/regression support beyond the UCI Breast Cancer binary schema.
- Expanding `mcp_servers/research_server` with literature/baseline retrieval tools and adding a CLI/API entrypoint for `ResearchOrchestrator`.

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## Author

**Mannat Goyal**  
Computer Engineering, Thapar Institute of Engineering and Technology  
GitHub: https://github.com/mannatgoyal
