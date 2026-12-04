# Request-level prediction

This package estimates **one LLM request's output tokens** and theoretical full
sequence KV payload. The default task-level FIFO runner uses prediction for
profiling. The `capacity_predicted` scheduler uses a calibrated upper estimate
for its in-flight reservation and falls back to the cap when needed. The runner
retains the configured `max_tokens` in both modes.

## Scheduler interface

```python
from prediction import (
    RequestFeatures, Observation, KVConfig, KVEstimator, create_predictor,
)

predictor = create_predictor("ema", artifact="results/models/ema.json")
kv = KVEstimator(config=KVConfig(
    layers=36, kv_heads=8, key_dim=128, value_dim=128,
    key_bytes=2, value_bytes=2,  # f16 K and V
))

features = RequestFeatures(
    request_id="run1:taskA:1:0",  # run, task, step, attempt
    context_id="run1:taskA",     # same conversation across requests
    prompt_tokens=2300,          # complete templated history, not doc_tokens
    max_output_tokens=768,
    step=1,
    context_class="long",     # original article category, fixed across turns
    response_class="long",
    previous_output_tokens=450,
    model_id="Qwen3-4B-Q8_0.gguf",
    target_words=(300, 400),
)
prediction = predictor.predict(features)
estimate = kv.estimate(features, prediction)

# Pass features, prediction and estimate with the request to your scheduler.
# The scheduler chooses point/upper/cap budgeting and decides when to dispatch.
# Once that request actually returns (not when the whole task ends):
predictor.observe(features, Observation(
    request_id=features.request_id, status="ok",
    actual_output_tokens=462, finish_reason="stop",
))
```

`Prediction` returns `estimated_output_tokens`, optional `upper_output_tokens`,
method, model/state version, calibration scope and an explicit fallback reason. Upper estimates
require independent calibration; they are not guaranteed coverage. Missing
artifacts/cold groups fall back conservatively (or to an EMA training mean).
Method/model mismatches are checked; prediction never exceeds the generation
cap. Linear and offline predictors remain frozen during serving. EMA updates
only after valid returned observations, in completion order. Do not observe the
same request twice or expose its label before predicting it.

`features.profile` derives SS/SL/LS/LL from `context_class` (original document
class) and `response_class` (requested answer length). Both are known before
generation. A short article stays short across all three turns, even when its
full history becomes large. Never classify the original document by thresholding
the growing `prompt_tokens`. Missing metadata stays `unknown`; the predictor
uses coarser fallbacks instead of guessing. The runner obtains these categories
from the task's context class, input tier or profile and rejects contradictions.

New predictors use `grouping="profile"` by default. Linear fits and EMA statistics
use a hierarchy: `(profile, step)` → `profile` → `(response_class, step)` →
`response_class` → global. A fine group needs `min_group_samples` observations
(default 3); the selected coarse scope is recorded in `fallback_reason`.
These counts are request observations, not independent documents. Three
observations alone do not establish reliability. Offline regression uses one
shared tree with explicit context/profile features, allowing information sharing
across sparse classes rather than forcing four undersampled trees.

Calibration similarly prefers `(profile, step)` → profile → response class →
global, recording the chosen scope in `Prediction.calibration_scope`. New
artifacts store group counts and margins. `grouping="baseline"` retains the
original global linear fit, response-class/step EMA, old tree features and global
residual margin. Existing artifacts retain their stored behavior when loaded;
passing new flags does not silently convert them into profile-aware models.

`KVEstimate` contains point/upper context tokens and KV bytes. Context is full
prompt + output, including cached prefix tokens. The bytes are theoretical
payload, not RSS, physical occupancy, or an incremental allocation. Idle caches,
prefix sharing, sequence duplication and eviction belong to scheduler/server
accounting. Do not add every turn's complete history as separate permanent
allocations. Unknown KV layout returns token estimates with byte fields `null`.

For Qwen3-4B with f16 K/V, this geometry gives 147,456 bytes/token. Model weight
quantization (Q8_0) is independent of KV precision. Other architectures or
quantized KV need an appropriate layout/bytes-per-token estimator.

## Collect real profiling observations without changing scheduling

Run from the repository root in the Python 3.12 environment. `httpx` and the
existing serving dependencies are required. Offline-tree training additionally
requires `python -m pip install -r requirements-prediction.txt`; saved JSON tree
inference does not need scikit-learn and never loads pickle files.

```bash
LLAMA_ARG_LOG_VERBOSITY=4 python -B experiment.py \
  --combination SS-LL -n 6 -C 1 --timeout 1200 \
  --prediction max_tokens --prediction-model-id Qwen3-4B-Q8_0.gguf \
  --out-dir results/prediction-profile-01
```

The baseline `max_tokens` predictor provides a conservative reference while
collecting data. You can also select `linear`, `ema` or `offline`. Use
`--prediction-artifact PATH` to load a trained artifact; untrained linear/offline
fall back to the cap. Each concurrency run starts with its own predictor state.

The optional flags are accepted by both `agent.py` and `experiment.py`:

| Flag | Purpose |
|---|---|
| `--prediction` | `off` (default), `max_tokens`, `linear`, `ema`, `offline` |
| `--prediction-artifact` | Portable JSON artifact matching the selected method |
| `--prediction-ema-alpha` | Cold EMA update coefficient, default 0.3; artifacts retain their trained alpha |
| `--prediction-grouping` | `profile` (default) or original `baseline`; a loaded artifact retains its stored grouping |
| `--prediction-min-group-samples` | Minimum support for fine groups, default 3; loaded artifacts retain their setting |
| `--prediction-model-id` | Stable model identity; defaults to model filename, which is not a weights checksum |
| `--prediction-kv-bytes-per-token` | Explicit known KV payload conversion |

Use a weights fingerprint as `model_id` when distinguishing files with the same
name. Keep tokenizer/template/server versions fixed; config records server info
and tokenizer settings. If no KV conversion is supplied, the runner derives one
only when a local GGUF is readable and the local server explicitly specifies
f16 K/V flags. Otherwise byte estimates remain unknown rather than guessing.

The runner uses the server's `/apply-template` then `/tokenize` on every complete
messages history (thinking off, generation prompt on, special tokens parsed).
These are additional HTTP calls; `tokenization_s` and `prediction_s` are recorded.
`llm_start` is emitted immediately before LLM dispatch, after preparation
and any wait for a scheduler permit.
Shadow runs include instrumentation overhead in task completion time and are
not directly comparable to an uninstrumented baseline without accounting for it.

Every enabled run writes:

- `predictions.jsonl`: prediction before dispatch and observation after return,
  with paired IDs, input features, document metadata, timing and actual usage.
- `predictor.initial.json` / `predictor.final.json`: initial and final states.
- `config.json.prediction`: settings, initial artifact hash and provenance.

Returned prompt usage is compared with the pre-execution count. Mismatches are
retained for diagnosis and excluded from online learning and offline labels.
Tokenizer or artifact errors fail explicitly; no document/word-count substitute
is used. `--test` with prediction enabled is rejected: fake replies cannot
establish real token length or KV behavior.

## Extract, split, train, calibrate and evaluate

```bash
python -m prediction extract results/prediction-profile-01/c1_n6 \
  --out results/request-data.jsonl
python -m prediction split results/request-data.jsonl \
  --out-dir results/request-splits --seed 0
python -m prediction train results/request-splits/train.jsonl \
  --method ema --alpha 0.3 \
  --calibration results/request-splits/calibration.jsonl --coverage 0.95 \
  --out results/ema.json
python -m prediction evaluate results/request-splits/test.jsonl \
  --artifact results/ema.json --out-dir results/ema-evaluation
```

Repeat `train` with `--method linear` and `--method offline` for the three-way
comparison. Training accepts `--grouping profile|baseline` (default `profile`)
and `--min-group-samples 3`; use the same splits to compare both versions, with
different artifact/output paths. Evaluation writes `by_profile.csv` and JSON
breakdowns for all four profiles, including explicit zero counts for missing
classes. Use `python -m prediction --help` and subcommand `--help` for details.
Output paths must be new to preserve earlier experiments.

Six tasks are an integration pilot, not enough for reliable tail calibration.
Collect broader independent documents across short/near/overload and short/long
response settings at low concurrency first. Multiple runs can be passed to
`extract`. Dataset splitting keeps the same article across steps, profiles and
replays on one side; hashes identify repeated document text. Training,
calibration and test documents must be disjoint. Repeating deterministic answers
does not create independent evidence. Test documents must not select alpha,
model parameters or calibration coverage.

Models:

- **Linear**: ordinary least squares, output = slope × full prompt + intercept,
  using supported profile/step fits and hierarchical fallback.
- **EMA**: profile/step training means, then causal online EMA, with support counts
  and hierarchical fallback; an entirely cold predictor uses the cap.
- **Offline**: deterministic shallow decision tree with input length, cap, step,
  context/response classes, profile, target words and previous output length. Training
  exports tree arrays to JSON for dependency-free inference.

Calibration uses one-sided empirical residual margins. EMA calibration replays
only already completed observations and restores the training initialization
before deployment. Coverage is a descriptive target, not a safety/SLA guarantee.
Runtime predictions retain the original generation cap.

## Freeze a broader four-profile experiment

First activate the same Python 3.12 environment used for serving, e.g.
`source .venv/bin/activate` on the EC2 host. The following preparation command
does not contact the model or create cloud resources:

```bash
python -m prediction workload task-generator/source/phase1-articles.toml \
  --seed 0 --development-run results/prediction-profile-01/c1_n6 \
  --out-dir results/profile-workload-02
```

This freezes all 30 articles with both response settings: 60 tasks / 180 expected
requests. SS and SL each have 10 tasks; LS and LL each have 20 (near + overload).
The plan assigns documents within each input tier: 6/2/2 train/calibration/test,
giving 18/6/6 articles and 108/36/36 expected requests overall. Counts assume
every request returns. All profiles/steps/replays of an article stay together.
The prior six inspected pilot documents are forced into training rather than
reused as a fresh test set. If those documents exceed a tier's training capacity,
preparation refuses rather than quietly exposing test data. Omit
`--development-run` only for a corpus with no previously inspected documents.

`plan.json` records the source hash, frozen document assignments, ordered task
IDs and workload hashes; `source.toml` is a preserved source snapshot. Per-partition
workload files are also written. Keep this whole folder with the run results.

After preparation, run the full workload explicitly on your existing experiment
host (this performs real inference and can take substantially longer than the
six-task pilot):

```bash
LLAMA_ARG_LOG_VERBOSITY=4 python -B experiment.py \
  --workload results/profile-workload-02/workload.jsonl \
  -C 1 --timeout 1200 --prediction max_tokens \
  --prediction-model-id Qwen3-4B-Q8_0.gguf \
  --out-dir results/profile-inference-02
python -m prediction extract results/profile-inference-02/c1_n60 \
  --out results/profile-data-02.jsonl
python -m prediction split results/profile-data-02.jsonl \
  --plan results/profile-workload-02/plan.json \
  --out-dir results/profile-splits-02
```

Use the same model ID as prior profiling if comparing artifacts. Validate known
labels and prompt-count matches before training, and preserve every failure.
The frozen plan applies even when some requests fail; missing responses do not
move articles between partitions. `split --plan` rejects unknown documents or
altered plan/source hashes. Do not redraw test documents after inspecting scores.
For data without a frozen plan, `split --stratify input_tier` provides grouped,
tier-stratified splitting, but it is not a substitute for reserving test articles
before tuning.

Train both versions against the same partitions to isolate the effect of
profile conditioning:

```bash
for grouping in baseline profile; do
  for method in linear ema offline; do
    python -m prediction train results/profile-splits-02/train.jsonl \
      --method "$method" --grouping "$grouping" --min-group-samples 3 \
      --calibration results/profile-splits-02/calibration.jsonl --coverage 0.95 \
      --out "results/profile-models-02/$grouping-$method.json"
  done
done
python -m prediction evaluate results/profile-splits-02/test.jsonl \
  --artifact \
    results/profile-models-02/baseline-linear.json \
    results/profile-models-02/baseline-ema.json \
    results/profile-models-02/baseline-offline.json \
    results/profile-models-02/profile-linear.json \
    results/profile-models-02/profile-ema.json \
    results/profile-models-02/profile-offline.json \
  --out-dir results/profile-evaluation-02
```

Inspect `summary.csv` and `by_profile.csv` together: MAE, signed bias, coverage,
overreservation, maximum underestimation and fallback counts. Absent profiles
have zero requests and null scores, not a perfect score. These are descriptive
results on a small synthetic corpus, not evidence of scheduler speedup. Keep
the test set out of decisions about alpha, minimum support or model complexity.

Extraction can reconstruct legacy runs without a sidecar from saved events and
workload manifests. Such prompt counts come from returned usage, not measured
pre-dispatch inputs, and their provenance is marked accordingly. Failed tasks'
earlier completed requests remain usable. Missing outputs, timeouts and unfinished
requests remain unknown, never zero. `finish_reason=length` is a valid label for
actual execution under the same cap, not the model's uncapped natural length.

Evaluation reports point error, bias, output-budget coverage, under/overreservation,
prediction overhead and grouped results. The
[scheduler comparison](../README.md#phase-2-capacity-schedulers)
measures serving performance with workload, configuration and quality checks held fixed.
