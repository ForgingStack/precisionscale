# PrecisionScale

PrecisionScale is a dependency-free Python library for **supervised online linear learning with configurable decimal precision**. It supports regression and binary logistic classification, sparse samples, adaptive per-coordinate learning rates, exact order-independent gradient aggregation, deterministic process-parallel batches, and integrity-checked checkpoints.

It does **not** claim unprecedented predictive accuracy. No algorithm can guarantee that on unspecified data. The verifiable goal is precise, reproducible numerical behavior with explicit failure modes.

## Verified properties

- Configurable working precision from 2 upward, subject to memory and runtime.
- Decimal arithmetic with explicit `ROUND_HALF_EVEN` rounding and stable logistic functions.
- Exact accumulation of rounded per-sample contributions before normalization.
- Aggregation independent of sample order, feature insertion order, shard order, and worker count.
- Atomic batch retry at increased precision when a nonzero AdaGrad accumulator increment or parameter step is rounded away.
- Strict mode raises `LostUpdateError` at `max_precision`; non-strict mode reports the lost-update count.
- Serial and process-parallel training produce identical checkpoint state for the same batches.
- JSON checkpoints round-trip exactly and support SHA-256 integrity verification.
- No runtime dependencies outside the Python standard library.

“Exact accumulation” is deliberately scoped: individual predictions, products, divisions, square roots, exponentials, and logarithms are rounded at the configured precision. The accumulator then adds those finite Decimal results exactly. This is not exact real arithmetic or a formal error bound for the complete learning algorithm.

## Install and test

Requires Python 3.11 or newer.

```bash
cd precisionscale
python3 -m pip install --no-deps .
python3 -m unittest discover -s tests -v
```

For a source-tree run without installation:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Quick start: online regression

```python
from precisionscale import AdaptiveLinearLearner, LearnerConfig, Sample

model = AdaptiveLinearLearner(LearnerConfig(
    task="regression",
    precision=50,
    max_precision=200,
    learning_rate="0.2",
))

samples = [
    Sample({0: "1.0", 4: "-0.5"}, "3.25"),
    Sample({0: "2.0", 4: "0.25"}, "5.0", weight="2"),
]
report = model.learn_batch(samples)
print(model.predict({0: "1.5", 4: "0.5"}))
print(report.loss, report.precision_after)

model.save("model.json")  # Also writes model.json.sha256.
restored = AdaptiveLinearLearner.load("model.json")
```

**The intercept is built in.** Every model has a trainable `bias`, initialized to zero and included automatically in every prediction. Do **not** add a constant `1` feature unless you deliberately want a second, collinear intercept. A sample with no features (`Sample({}, target)`) trains the built-in intercept directly. The regression test suite learns `y = 2x + 1` using only the `x` feature.

If predictions appear stuck away from the target, inspect the learning rate, number of epochs, feature/target scaling, evaluation split, and any precision-limit errors. Adding a constant feature can change optimization dynamics, but it is not needed to enable an intercept.

Floats are converted through their decimal string representation. Strings or `Decimal` instances are preferable when input digits must be preserved exactly.

## Logistic classification

```python
from precisionscale import AdaptiveLinearLearner, LearnerConfig

model = AdaptiveLinearLearner(LearnerConfig(
    task="logistic", precision=60, max_precision=240, learning_rate="0.3"
))
model.learn_one({0: 2.0, 1: 1.0}, 1)
model.learn_one({0: -2.0, 1: 1.0}, 0)
probability = model.predict({0: 1.5, 1: 1.0})
label = model.predict_label({0: 1.5, 1: 1.0})
```

Targets must be in `[0, 1]`. `predict_label` thresholds at probability 0.5.

## Deterministic process-parallel training

```python
from precisionscale import DataParallelTrainer

with DataParallelTrainer(model, workers=4) as trainer:
    reports = trainer.fit(samples, batch_size=64)
```

For the same model, samples, and batch boundaries, worker count does not change the resulting state. Workers compute per-shard exact accumulators; the coordinator merges them without intermediate addition rounding. Process startup and serialization can exceed the benefit on small batches.

This is synchronous **single-host data parallelism**, not a network-distributed parameter server. A cluster adapter would need authenticated transport, fault recovery, backpressure, and exactly-once batch semantics; those are not implemented.

## Stable sparse feature hashing

```python
from precisionscale import StableFeatureHasher

hasher = StableFeatureHasher(n_features=2**20, signed=True)
row = hasher.transform({"country:CA": 1, "device:mobile": 1})
```

BLAKE2-based indices are stable across processes and Python hash seeds. Signed hashing reduces systematic collision bias but does not eliminate collisions. Colliding values are accumulated exactly before rounding at the hasher's configured precision.

## Algorithm

For each sample, the linear score is:

```text
z = bias + Σ(weight[i] × feature[i])
```

Regression uses `prediction = z` and half squared error. Logistic learning uses a stable sigmoid and binary cross-entropy. Per-sample gradient contributions are rounded at working precision, then exactly accumulated and normalized by total positive sample weight.

AdaGrad supplies the self-tuning step sizes:

```text
accumulator[i] = accumulator[i] + gradient[i]²
weight[i]      = weight[i] - learning_rate × gradient[i] / sqrt(accumulator[i])
```

The bias uses the same update without L2 regularization. With default `l2=0`, work is proportional to nonzero sample features plus active batch features. With nonzero L2, every active model weight participates in each update, increasing work and memory access.

## Precision escalation and stopping

If a nonzero squared-gradient increment or parameter step disappears during addition, the learner retries the entire batch at higher precision. Parameter state is not partially applied. Already increased configuration precision is retained if a later attempt fails.

At `max_precision`:

- `strict_numerics=True` raises `LostUpdateError`; use this when silent numerical loss is unacceptable.
- `strict_numerics=False` applies the rounded update and reports `lost_updates_at_limit`.

AdaGrad's steps naturally become small. Training to extremely small gradients can therefore hit the precision limit. Use an evaluation-based stopping policy, raise the limit when justified, or explicitly accept reported losses in non-strict mode. Precision escalation detects lost accumulator/parameter updates; it cannot detect every possible loss of information in an earlier rounded prediction or transcendental operation.

## Public proof

Run the fail-closed verification script against an installed release:

```bash
precisionscale-verify --output precisionscale-receipt.json
```

It trains on 2,000 samples from `y = 3*x0 - 2*x1 + 0.5*x2 + 10`, tests on 500 unseen samples without a constant feature, checks a known-answer prediction, compares serial/two-process state hashes, exercises logistic classification, and verifies 80-digit aggregation. The JSON receipt records measured values and explicit pass criteria. A failed check produces a nonzero exit status.

See [RELEASE.md](RELEASE.md) for the Trusted Publishing and public-release verification procedure.

## Benchmark

```bash
PYTHONPATH=src python3 benchmark.py
```

The benchmark uses fixed-seed synthetic sparse regression, five trials per worker count by default, 50-digit training, and an 80-digit cancellation demonstration. It records raw trials and model hashes in `benchmark-results.json`.

Example smaller run:

```bash
PYTHONPATH=src python3 benchmark.py \
  --samples 300 --features 16 --nonzero 4 --epochs 2 \
  --workers 1,2 --repeats 3 --output results.json
```

Matching hashes establish numerical equivalence only. Throughput measurements apply only to the recorded host and synthetic workload. They do not establish predictive superiority over other algorithms.

## Operational limits and failure modes

See [ENGINEERING.md](ENGINEERING.md) for invariants, complexity, validation boundaries, and release gates. The principal limitations are:

- Linear regression/logistic models only; no deep representation learning.
- Supervised labels required; no unsupervised, reinforcement, or autonomous self-improvement loop.
- No automatic concept-drift response or general hyperparameter search.
- No GPU, network cluster, asynchronous updates, or built-in distributed fault recovery.
- Arbitrary precision costs CPU and memory; extreme exponent alignment is guarded and can fail loudly.
- The learner and trainer are not thread-safe; use one writer per model.
- Checksums detect modified content only when the sidecar is trusted; they do not authenticate an attacker-controlled checkpoint pair.
- No claim of state-of-the-art accuracy, universal speedup, or formal whole-algorithm verification.
