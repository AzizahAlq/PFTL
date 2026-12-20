# PFTL — research source collection (Docker snapshot)

Personalized Federated Transfer Learning for Intrusion Detection across Networks with Heterogeneous Feature Spaces, Model Architectures, and Label Spaces.

**Release status: provisional.** Phase Two now uses the exact source files provided in the archive extracted from the user's locally loaded image `pftl-phase2:tf2.16.2` (Linux AMD64; reported local image ID 2909613741f3). The build recipe has been included as supplied. This is not yet a verified snapshot of the latest RunPod runs. Phase Three sources are recovered candidates and not yet verified against KFUPM SLURM.

## Layout

- `phase_one/`: binary intrusion detection: Standalone, FedAvg, FedBN, FedProx, FedClassAvg, FedPer, FedRep, and PFTL; with resource profiling and analysis scripts.
- `phase_two/`: the Docker-extracted source tree, including experiments 1–4 and `Phase2_PFTL_Studies/` (batch runners, fixed protocols, protobuf regeneration scripts, and requirements). Do not substitute files from the older Mac archive without checking the associated run provenance.
- `phase_three/`: original backup, recovered candidates, alternatives and Phase Two reference sources; these remain separate. See `phase_three/README_RECOVERY.md`.
- `datasets/`: supplied preparation scripts and limited mapping/manifest files from the earlier local archive. These do not constitute complete datasets and the old disjoint-label maps do not establish the revised 1,000-sample protocol.
- `legacy_reference/phase_two_mac/`: six prior analysis/collection scripts not present in the Docker source tree, preserved for reference; verify their paths and result schema before use.
- `Dockerfile.phase2`, `Dockerfile.phase2.dockerignore`, `phase2-entrypoint.sh`: root-level image build and launch files. `Phase2_Docker_Recipe/` retains the original recipe folder, including the original detailed instructions.
- `SOURCE_COLLECTION_MANIFEST.tsv`, `PHASE_TWO_SOURCE_COMPARISON.tsv`, `COLLECTION_CHECKS.md`: provenance, comparison, and checks.

## Phase Two container

The existing local image was successfully loaded and started on the Mac using linux/amd64 emulation. NVIDIA acceleration requires a suitable Linux GPU host. This newly assembled repository has **not** been rebuilt or GPU-tested here.

Build from this repository's root, once the latest GPU source corrections have been synchronized:

```bash
docker buildx build --platform linux/amd64 --load \
  -f Dockerfile.phase2 -t pftl-phase2:revised .
```

The supplied root recipe creates two Python environments inside the GPU image (exp1/studies; aligned experiments 2/3/4). Build context references have been checked. Use the root-level Dockerfile and its matching ignore file; the duplicate recipe folder is kept for provenance, not a second build context.

On a Linux NVIDIA host with the necessary Docker GPU support:

```bash
docker run --rm --gpus all pftl-phase2:revised phase2-run studies gpu-check
```

Mount the **exact** external datasets and verified split artifacts (read-only), and a writable results path. Follow `Phase2_Docker_Recipe/README_Docker.md` and the experiment READMEs, but specify the actual manuscript settings rather than blindly using defaults. For example, Experiment 3 FedProto, ten matched seeds, 50 rounds:

```bash
mkdir -p docker_results
docker run --rm --gpus all --shm-size=8g \
  -v "$PWD/datasets:/data:ro" \
  -v "$PWD/phase_two:/splits:ro" \
  -v "$PWD/docker_results:/results" \
  pftl-phase2:revised phase2-run 3 FedProto \
  --seed 32 123 12 999 308 5 77 45 101 190 \
  --rounds 50 --tag matched10_comparison --execute --resume
```

This example requires the complete aligned dataset files and matching verified split directory in the mounted folders; neither is supplied by this archive. The fixed protocol must verify them before training. For other runs, use the exact method, seed set and round count corresponding to the recorded results. Rebuilding at a later date can resolve different transitive dependency versions; preserve the actual image and dependency inventory from the reported runs.

## Before public release

1. Obtain the exact current `/root/PFTL_2/phase_two` source snapshot from RunPod. Compare it against the image-extracted version. The latter predates some corrections, especially the studies GPU compilation fix. Do not claim that these files generated all revised results.
2. Recover the definitive Phase Three source and results from KFUPM SLURM. The recovery archive identifies incomplete heterogeneous label-flipping and membership inference coverage; validate each recovered variant.
3. Supply complete original datasets from permitted sources, with verified hashes and fixed split indices. Several older local dataset files appeared truncated; do not use those partial copies. Dataset and results archives are intentionally omitted.
4. Replace machine-specific paths only after checking the exact original run configuration. Validate dependency resolution, data splits, GPU execution, and statistical analysis outputs on a clean environment.
5. Retain the current GitHub history and backup until release verification is complete. This archive has not been published.

Original training source files have not been rewritten; the updated archive contains copied files plus documentation and inventories.
