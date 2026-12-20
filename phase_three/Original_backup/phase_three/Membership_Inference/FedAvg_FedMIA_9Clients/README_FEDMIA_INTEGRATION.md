# FedMIA integration: verified scope and remaining requirements

This project preserves the supplied nine-client launcher, CNN, dataset preprocessing, and aggregation.

## Critical architecture limitation

The existing `PTFL_Aggregator.py` aggregates only the two `shared_dense` tensors.
The clients retain their private convolutional feature extractors, adapters, and classifiers.
This is **not conventional full-model FedAvg**, despite the existing method label.
The server does not possess enough model information to calculate the per-sample
gradient of the target prediction with respect to shared weights by itself.

Therefore, the CVPR 2025 FedMIA-I/II algorithms cannot be faithfully reproduced
from the existing `observed_client_updates` NPZ files or final MIA probability exports.
A server-only passive FedMIA-II implementation would require either a truly shared
full-model architecture, or a different, explicitly declared privileged audit threat model.

## Included

- `fedmia/verify_capture.py`: check that all nine client updates were captured for each round.
- `fedmia/analyze.py`: a FedMIA-style reference-distribution scoring stage for
  **externally measured** candidate-specific round/client data. It fails explicitly
  if measurements are missing. This is not a validated reproduction of FedMIA.
- Existing ML-Leaks and Plato scripts are unchanged.

## To run

1. `python run_fedavg.py`
2. `python fedmia/verify_capture.py`
3. `python fedmia/analyze.py` (requires real candidate measurements; currently fails safely)

## Required measurement schema

`fedmia/measurements/seed_64.npz` must contain:
- `scores`: float array `[rounds, 9, candidates]`, consistently oriented with larger values meaning greater membership evidence
- `membership`: binary array `[candidates]` with verified membership relative to the target client
- `client_ids`: string array `["client1", ..., "client9"]`
- `measurement`: string scalar `"gradient_cosine"` for the supplied analyzer

For proper FedMIA, measurements must be computed using the *same candidate*
against each client update in each round, with the correct model state and
training data separation. Membership labels must be held out from attack scoring.
Do not substitute final prediction probabilities, client update norms, or random scores.

## Research decision needed

A faithful semi-honest server attack against FedAvg requires a full-model shared
FedAvg implementation. Retaining this personalized shared-layer CNN instead
would require explicitly redefining the attacker and implementing a defensible
partial-parameter attack, which is not equivalent to the published FedMIA-II.

The current analyzer is a scaffold, not FedMIA-I or FedMIA-II results.
