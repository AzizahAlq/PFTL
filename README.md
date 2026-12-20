# Personalized Federated Transfer Learning (PFTL)

Research code accompanying the manuscript:

**Personalized Federated Transfer Learning for Intrusion Detection across Networks with Heterogeneous Feature Spaces, Model Architectures, and Label Spaces**

PFTL supports collaborative intrusion detection across heterogeneous networks while retaining client-specific models. Each client maintains private model components and exchanges a compact shared representation. An adaptive personalization mechanism and a validation-based acceptance gate regulate the incorporation of transferred knowledge.

The repository organizes the experimental implementations, baselines, sensitivity studies, statistical analysis utilities, dataset preparation scripts, and container configuration used in the manuscript revision.

## Repository structure

| Directory | Description |
| --- | --- |
| `phase_one/` | Binary intrusion detection with PFTL, Standalone, FedAvg, FedBN, FedProx, FedClassAvg, FedPer, and FedRep; resource profiling and statistical analysis. |
| `phase_one/sensitivity/` | Sensitivity studies covering personalization weights, shared representation dimension, adapter depth, shared-layer depth, and pooling, with epsilon and static/adaptive implementation variants, experiment runners, and available analysis outputs. |
| `phase_two/` | Multi-class intrusion detection experiments addressing feature-space, architecture, and label-space heterogeneity, including prototype-based and alignment-based baselines. |
| `phase_two/Phase2_PFTL_Studies/` | Hyperparameter sensitivity and ablation studies, including gamma initialization, epsilon, adaptive update parameters, and additional component-level settings. |
| `phase_three/` | Robustness and privacy evaluation sources, including recovered label-flipping implementations and membership/property inference materials; see the recovery notes for provenance and verification status. |
| `scalability/` | Virtual-client scalability experiments and analysis utilities. |
| `unseen_client/` | Experiments evaluating transfer to previously unseen clients. |
| `statistical_analysis/` | Statistical comparison and result-processing scripts. |
| `datasets/` | Dataset preparation scripts, available processed datasets, label mappings, and partition metadata. |
| `Phase2_Docker_Recipe/` | Detailed container build and execution instructions for Phase Two. |

## Experimental phases

### Phase One — Binary intrusion detection

Evaluates personalized federated transfer learning across heterogeneous intrusion-detection clients and compares predictive performance, communication overhead, computational resource usage, and model design choices against the selected baselines.

The sensitivity package contains the original experiment implementations and available result tables. Its PFTL completion manifests report ten completed training seeds per recorded result folder. Consult the actual seed identifiers rather than inferring the number of runs from historical filenames.

### Phase Two — Multi-class intrusion detection

The experimental suite contains four settings:

| Experiment | Evaluation setting |
| --- | --- |
| Experiment 1 | Heterogeneous intrusion-detection datasets and feature spaces |
| Experiment 2 | Aligned label spaces using virtual-client partitions of the ToN-IoT dataset |
| Experiment 3 | Model-architecture heterogeneity with aligned label spaces |
| Experiment 4 | Heterogeneous model architectures and disjoint attack-label spaces |

The methods evaluated across these experiments include Standalone, PFTL, Static PFTL, FedProto, FedGH, and AlignFed, as applicable to each experimental setting. Batch runners, fixed-split protocols, and analysis scripts are provided in the corresponding experiment directories. The studies directory contains the separate hyperparameter and ablation experiments.

### Phase Three — Robustness and privacy evaluation

Phase Three investigates robustness under label-flipping attacks and privacy exposure through inference-based evaluations. The recovered label-flipping collection includes homogeneous FedAvg, FedProto, and PFTL implementations, together with heterogeneous FedProto and PFTL implementations.

The recovered source and result packages should be matched to their original execution configurations before reproducing manuscript tables. The original recovery notes distinguish verified result coverage from training-source provenance; complete end-to-end verification of all recovered Phase Three variants is still pending.

## Datasets and reproducibility

Dataset preparation and partitioning information is organized under `datasets/`. Expected data locations include:

- `datasets/phase_one_datasets/` — six binary intrusion-detection client datasets.
- `datasets/phase_two_datasets/experment1_mapped/` — six mapped multi-class datasets for Experiment 1 and the Phase Two sensitivity studies.
- `datasets/phase_two_datasets/ton_iot_10_virtual_clients/` — ToN-IoT virtual-client partitions used in Experiments 2 and 3.
- `datasets/phase_two_datasets/DISJOINT_ATTACK-LABEL_dataset_1000/` — revised disjoint-label datasets for Experiment 4.
- `datasets/phase_three_datasets/` — nine CIC-IDS-2017 client partitions required by the corresponding homogeneous robustness experiments.

The directory names describe the expected layout; not every required dataset or split artifact is necessarily distributed in the repository. In particular, the full original Phase Three partitions must be recovered and verified before those experiments are rerun. Use the dataset versions and split indices corresponding to the reported results. Do not use truncated files or earlier disjoint-label partitions as substitutes.

For experiments using the fixed-split protocol, the data partition seed is 42 and training seeds are supplied separately. Compare methods using identical verified partitions and the matched training seeds reported in the manuscript. Round counts and available methods differ by experiment.

## Phase Two Docker environment

A container recipe is provided for Linux AMD64 systems with an NVIDIA GPU and compatible Docker GPU support. The source tree was initially collected from the locally exported image `pftl-phase2:tf2.16.2`, which was successfully loaded and started on Apple Silicon using AMD64 emulation. Native NVIDIA GPU execution requires an appropriate Linux GPU host.

The supplied recipe uses TensorFlow 2.16.2 and creates separate Python environments for Experiment 1 and the studies, and for Experiments 2–4.

### Build the image

From the repository root:

```bash
docker buildx build --platform linux/amd64 --load \
  -f Dockerfile.phase2 -t pftl-phase2:revised .
```

### Check GPU visibility

On a compatible Linux NVIDIA host:

```bash
docker run --rm --gpus all \
  pftl-phase2:revised phase2-run studies gpu-check
```

### Run an experiment

The following example runs Experiment 3 with FedProto, ten matched training seeds, and 50 communication rounds. It assumes the repository's dataset directory contains the complete aligned dataset files and that the original fixed-split artifacts have been placed in `phase_two/Experiment3/splits_fixed42/`.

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

The entrypoint verifies existing split artifacts before training. It does not silently replace missing or incompatible partitions. The results directory is mounted separately so the experimental outputs persist outside the container. Use a new tag for incomplete or incompatible runs when required by the runner.

The Docker launch files are `Dockerfile.phase2`, `Dockerfile.phase2.dockerignore`, and `phase2-entrypoint.sh`. Further details are provided in [the Docker instructions](Phase2_Docker_Recipe/README_Docker.md).

## Source and result provenance

The repository brings together the original research implementations, the Phase Two Docker-extracted snapshot, and recovered experimental sources and analysis outputs. The source collection inventories (`SOURCE_COLLECTION_MANIFEST.tsv`, `PHASE_TWO_SOURCE_COMPARISON.tsv`, and `COLLECTION_CHECKS.md`) document the earlier collection process and are not a manifest of all subsequent repository updates.

The Docker-extracted snapshot predates some corrections made during the GPU experiments. In particular, the studies required a GPU compilation compatibility correction. The current container recipe and all recovered variants have not been independently rebuilt and rerun end to end against every reported result. Reproduction therefore requires checking the corresponding source version, dependencies, datasets, fixed partitions, seeds, and round counts.

Large checkpoints, transient training logs, duplicate dataset copies, and temporary files are generally excluded from the source release. Available final metrics, statistical summaries, and experiment configuration files are retained where appropriate. Refer to the experiment-specific documentation for detailed execution and analysis instructions.
