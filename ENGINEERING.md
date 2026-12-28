# Engineering contract

## Scope and non-goals

PrecisionScale implements deterministic online optimization for linear regression and binary logistic classification. Its distinguishing mechanisms are arbitrary-precision Decimal arithmetic, exact aggregation of rounded per-sample contributions, adaptive precision retries, and reproducible local data parallelism.

It is not a universal self-learning system. Predictive quality remains bounded by model capacity, feature quality, labels, data distribution, regularization, and optimization settings.

## State invariants

1. Feature indices are non-negative integers; Boolean indices are rejected.
2. Numeric inputs must be finite. Logistic targets lie in `[0, 1]`. Sample weights are non-negative.
3. Every training batch has at least one positive sample weight.
4. AdaGrad accumulators are non-negative; updated accumulators are positive for nonzero gradients.
5. A batch applies parameter changes only after the complete update succeeds at an accepted precision.
6. Repeated runs with identical configuration, samples, and batch boundaries produce identical serialized state.
7. Serial and process-parallel runs produce identical state independent of worker count.
8. Checkpoints preserve Decimal values as strings, never binary floats.

## Numerical contract

- The local Decimal context sets precision, `ROUND_HALF_EVEN`, and explicit exponent limits.
- Per-sample arithmetic rounds at working precision.
- Exact accumulators align signed integer coefficients at a common exponent. Addition and merge perform no rounding.
- `value()` performs the accumulator's documented rounding step under the active context.
- Predictions sort feature indices and exactly accumulate products with the bias.
- Gradients are normalized only after exact aggregation.
- Sigmoid and logistic loss use sign-specific branches to avoid catastrophic exponential overflow.
- Automatic escalation covers rounded-away accumulator increments and parameter steps. It is not a complete interval-arithmetic proof.

## Complexity

For a batch of `B` samples with at most `k` nonzero features each and `U` active features:

- Prediction/gradient arithmetic: approximately `O(B × k)` sparse operations.
- Gradient state: `O(U)` exact accumulators plus model state.
- Exact addition cost also depends on coefficient length and exponent alignment, so operation count alone does not bound wall time.
- Nonzero L2 touches all stored weights per batch.
- Process parallelism adds snapshot, shard, and accumulator serialization costs.

## Failure handling

| Condition | Required behavior |
|---|---|
| NaN or infinity | Reject before learning |
| Negative feature index | Reject |
| Invalid logistic target | Reject |
| Negative sample weight | Reject |
| All-zero batch weights | Reject |
| Excessive exact-exponent alignment | Raise `NumericalRangeError` |
| Nonzero update lost below maximum precision | Retry whole batch at higher precision |
| Nonzero update lost at maximum precision, strict mode | Raise `LostUpdateError` |
| Nonzero update lost at maximum precision, non-strict | Apply and report count |
| Checkpoint checksum mismatch | Reject checkpoint |
| Unsupported checkpoint format | Reject checkpoint |

## Checkpoint security

Checkpoint JSON is data-only; loading does not execute code. SHA-256 detects content changes when the expected sidecar is obtained through a trusted channel. If an attacker can replace both files, the checksum provides no authenticity. Production deployments should sign checkpoints or use authenticated storage, restrict file permissions, and enforce input-size limits.

The alignment guard limits one class of memory denial-of-service, but callers must still impose request, batch, feature-count, precision, and execution-time limits on untrusted workloads.

## Release gates

A release candidate passes only when all commands succeed:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m compileall -q src tests benchmark.py
PYTHONPATH=src python3 benchmark.py --samples 300 --features 16 --nonzero 4 \
  --epochs 2 --workers 1,2 --repeats 3 --output release-benchmark.json
python3 -m pip wheel --no-deps --no-build-isolation .
```

Review requirements:

- No failed or skipped test is hidden.
- Serial/parallel hashes match for every benchmark trial.
- Raw benchmark trials are retained with environment and workload metadata.
- README limitations remain accurate for any new capability.
- No accuracy, precision, scaling, or superiority claim is made without corresponding evidence.

## Known unfinished work

- Network-distributed training and crash recovery.
- Dense and sparse benchmark coverage across larger machines and datasets.
- Independent comparison against established float64 and arbitrary-precision learners.
- Formal error bounds covering the entire optimization loop.
- Concept-drift detection, automated stopping, and broader hyperparameter adaptation.
- Thread-safe model ownership and production authentication for checkpoints.
