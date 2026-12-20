# Homogeneous MIA — PFTL / FedAvg / FedProto

## Status (read before running)

This package includes the **existing nine-client/server training code** for each
method, a standalone PLATO-style CatBoost attack evaluator, and FedMIA-I/II
Gaussian all-for-one scoring from observed multi-round measurements. It includes
the supplied FedMIA author's source as a reference.

**Not yet a verified end-to-end reproduction.** In particular, the PFTL and
FedProto projects included here are property-inference training projects, and
must be adapted to **membership inference** before being used as MIA targets.
They presently modify target-client DDoS prevalence and are therefore NOT
valid untouched MIA training runs. The evaluator deliberately refuses to
invent missing per-record measurements.

The FedAvg reference FedMIA evaluator in `references/FedAvg_prior/` supports
retrospective measurements from a completed FedAvg run with saved round-level
global model and local client updates. That reference describes itself as
FedMIA-inspired, NOT an exact line-by-line reproduction.

## Scope and experimental contract

- Nine separate clients, common CNN feature dimensions and class mapping
- Dataset: CIC-IDS-2017 (use mutually disjoint client partitions)
- Fixed split seed 42; training seeds 64 256 321 456 567 678 789 1024 2048 3141
- 30 communication rounds, 70/15/15 split
- Server-side honest-but-curious attacker for FedMIA; black-box for PLATO
- Member: target client's train record; nonmember: content-disjoint held-out record
- Shadow training records must be separate from evaluated candidates
- Preserve each method's communication boundary:
  PFTL shared-layer only; FedAvg full-model; FedProto class prototypes
- Do not call privileged full-local-model PFTL/FedProto gradients "server-visible".

## Measurement interface

Create one `.npz` per method, seed and target client containing:

- `membership`: [N] binary 1 member / 0 nonmember
- `target_index`: integer 0..8
- `loss_measurements`: [T,9,N] per-round per-client candidate losses
- `cosine_measurements`: [T,9,N] per-round candidate gradient/update cosines
- `shadow_probabilities`: [M,8] calibrated softmax of independent shadow data
- `shadow_membership`: [M] independent shadow member/nonmember labels
- `candidate_probabilities`: [N,8] candidate softmax for PLATO

FedMIA-I / FedMIA-II need the first four fields. PLATO needs the
last three plus membership. Candidate measurements must be derived from
the actual trained checkpoints and observed client updates, not random
numbers. For FedProto, a naive parameter-gradient cosine is NOT valid
because the server observes class prototypes rather than model gradients;
the corresponding attack is an adaptation, not faithful FedMIA-II.

## Evaluate after measurement capture

```bash
python attacks/validate_measurements.py /path/to/observations.npz
python attacks/evaluate.py --method FedAvg --seed 64 --target-client 1 \
  --measurements /path/to/observations.npz --output results/FedAvg/seed_64/client1
```

Dependencies: numpy, pandas, scipy, scikit-learn, catboost (for PLATO).
Training additionally requires tensorflow, grpcio and other project dependencies.

## What remains for a valid three-method study

1. Replace property-inference sampling in each training launcher with a
   clean membership experiment using immutable train/val/test manifests.
2. Save each client's *actual server-visible* per-round payload and round
   model state without exposing private layers in PFTL or FedProto.
3. Implement and validate method-specific candidate measurements. In
   particular, original FedMIA-II's gradient cosine is not directly
   applicable to prototype-only communication.
4. Audit record overlap and class mapping; compare to official FedMIA
   reference implementation on the same observation arrays.
5. Run one client, one seed, two rounds before 9 x 10 x 30.

No MIA outcomes are included or claimed.
