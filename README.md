# Personalized Federated Transfer Learning (PFTL)

Research code accompanying the manuscript:

**Personalized Federated Transfer Learning for Intrusion Detection across Networks with Heterogeneous Feature Spaces, Model Architectures, and Label Spaces**

PFTL supports collaborative intrusion detection across heterogeneous networks while retaining client-specific models. Each client maintains private model components and exchanges only the parameters of a compact shared representation. An adaptive personalization mechanism and a validation-based acceptance gate regulate the incorporation of transferred knowledge.

This repository contains experimental implementations, baseline methods, sensitivity studies, statistical analysis utilities, datasets, experimental results, and container configurations accompanying the revised manuscript.

## Reproduce Table 13 (Experiment 4) with One Command

```bash
docker run --rm azizhalq/pftl-phase2:latest phase2-run table4
```

The updated Docker recipe bundles the Experiment 4 dataset and corresponding fixed-split artifacts, enabling Table 13 reproduction without external dataset mounts.

Docker Hub: https://hub.docker.com/r/azizhalq/pftl-phase2

See [Phase2_Docker_Recipe/README_Docker.md](Phase2_Docker_Recipe/README_Docker.md) for detailed instructions.

## Repository Structure

| Directory or File | Description |
|---|---|
| `phase_one/` | Binary intrusion detection experiments, baseline comparisons, resource profiling, and statistical analysis. |
| `phase_one/sensitivity/` | Architectural sensitivity studies and personalization ablations. |
| `phase_two/` | Multi-class intrusion detection experiments addressing feature-space, model-architecture, and label-space heterogeneity. |
| `phase_two/Phase2_PFTL_Studies/` | Hyperparameter sensitivity and component-level ablation studies. |
| `phase_three/` | Label-flipping robustness, membership inference, property inference, and associated sensitivity experiments. |
| `scalability/` | Virtual-client scalability experiments and analysis utilities. |
| `unseen_client/` | Transfer-learning experiments involving previously unseen clients. |
| `statistical_analysis/` | Statistical comparison and result-processing utilities. |
| `datasets.zip` | Compressed archive containing experimental datasets for all three phases. |
| `Final_Results/` | Consolidated experimental results and statistical analyses. |
| `Phase2_Docker_Recipe/` | Phase Two container build and execution instructions. |

## Dataset Download and Preparation

The experimental datasets are distributed as a compressed archive, `datasets.zip`, managed using Git Large File Storage (Git LFS).

Install Git LFS before downloading the dataset archive.

```bash
git lfs install

git lfs pull --include="datasets.zip"

unzip datasets.zip
```

Run these commands from the repository root.

After extraction, the datasets should follow this directory structure:

```text
datasets/
├── phase_one_datasets/
├── phase_two_datasets/
│   ├── experment1_mapped/
│   ├── ton_iot_10_virtual_clients/
│   └── DISJOINT_ATTACK-LABEL_dataset_1000/
└── phase_three_datasets/
```

The principal dataset locations are:

| Dataset location | Purpose |
|---|---|
| `datasets/phase_one_datasets/` | Binary intrusion detection experiments. |
| `datasets/phase_two_datasets/experment1_mapped/` | Six heterogeneous multi-class datasets used in Experiment 1 and associated sensitivity studies. |
| `datasets/phase_two_datasets/ton_iot_10_virtual_clients/` | ToN-IoT virtual-client partitions used in Experiments 2 and 3. |
| `datasets/phase_two_datasets/DISJOINT_ATTACK-LABEL_dataset_1000/` | Revised disjoint-label datasets used in Experiment 4. |
| `datasets/phase_three_datasets/` | Dataset partitions used in the corresponding Phase Three robustness and privacy experiments. |

Use the dataset versions, label mappings, and fixed-split artifacts corresponding to the reported experimental configurations. Do not substitute earlier or truncated dataset versions.

## Experimental Phases

### Phase One — Binary Intrusion Detection

Phase One evaluates PFTL across heterogeneous intrusion detection clients.

The evaluated methods include:

- Standalone
- FedAvg
- FedBN
- FedProx
- FedPer
- FedRep
- FedClassAvg
- PFTL

The evaluation covers predictive performance, communication overhead, computational resource consumption, and architectural design choices.

The sensitivity studies investigate personalization weights, shared representation dimensions, adapter depth, shared-layer depth, pooling strategies, and static versus adaptive personalization.

The main baseline evaluation uses 30 matched training seeds. Architectural sensitivity studies use their corresponding matched-seed configurations.

### Phase Two — Multi-Class Intrusion Detection

Phase Two investigates collaborative learning under heterogeneous experimental settings.

| Experiment | Evaluation setting |
|---|---|
| Experiment 1 | Heterogeneous intrusion detection datasets and feature spaces. |
| Experiment 2 | Aligned label spaces using ToN-IoT virtual-client partitions. |
| Experiment 3 | Model-architecture heterogeneity with aligned label spaces. |
| Experiment 4 | Heterogeneous model architectures and disjoint attack-label spaces. |

The evaluated methods include Standalone, Static PFTL, adaptive PFTL, FedProto, FedGH, and AlignFed, as applicable to each experimental setting.

The corresponding experiment directories contain batch runners, fixed-split protocols, model implementations, and analysis utilities.

Additional analyses investigate:

- Personalization-weight initialization.
- Validation-gate tolerance.
- Adaptive personalization update parameters.
- Static and adaptive personalization.
- Shared representation dimensions.
- Validation-set sensitivity.
- Client-specific representation quality and matched linear-probe analysis.

### Phase Three — Robustness and Privacy Evaluation

Phase Three evaluates robustness against malicious clients and privacy exposure under inference-based attacks.

The evaluation includes:

- Label-flipping attacks under homogeneous and heterogeneous model architectures.
- Mean, coordinate-wise median, and trimmed-mean aggregation.
- Combined validation-gate and adaptive-personalization analysis.
- Membership inference attacks.
- Property inference attacks.
- Comparisons involving PFTL, FedProto, and FedAvg, where applicable.

The Phase Three directory contains experimental implementations and associated analysis utilities. Consolidated experimental results are organized under `Final_Results/`.

Use the experiment-specific configurations and corresponding dataset partitions when reproducing these evaluations.

## Experimental Results and Statistical Analysis

The `Final_Results/` directory contains consolidated results and statistical analysis outputs accompanying the manuscript.

The experimental analyses include, where applicable:

- Predictive performance metrics.
- Client-level and federation-level comparisons.
- Matched-seed statistical tests.
- Confidence intervals and standardized effect sizes.
- Communication and computational resource measurements.
- Architectural and hyperparameter sensitivity analyses.
- Robustness and privacy evaluations.

For Experiment 4, the overall comparison uses 20 matched training seeds. The reported significance test is the two-sided Wilcoxon signed-rank test, while the confidence interval for the mean paired difference is calculated using the Student's t-distribution.

The original Experiment 4 results produce the following overall Macro-F1 statistics:

| Metric | Value |
|---|---:|
| PFTL Macro-F1 | 0.9256 |
| FedProto Macro-F1 | 0.9096 |
| Mean paired difference | 0.0160 |
| 95% confidence interval | [−0.0056, 0.0376] |
| Cohen's dz | 0.3473 |
| Wilcoxon p-value | 0.0696 |

Minor numerical differences may occur across hardware platforms, software environments, and TensorFlow execution configurations.

## Fixed-Split Reproducibility

For experiments using the fixed-split protocol, the data partition seed is 42, while training seeds are supplied separately.

Methods should be compared using identical verified data partitions and matched training seeds.

Experiment-specific configurations define:

- Participating clients.
- Dataset versions and label mappings.
- Training, validation, and test partitions.
- Model architectures.
- Training seeds.
- Communication rounds.
- Aggregation and personalization settings.

Consult the corresponding experimental configurations and supplementary materials for the exact settings used in each reported evaluation.

## Phase Two Docker Environment

A Docker environment is provided to facilitate Phase Two experimental reproducibility.

The container recipe uses TensorFlow 2.16.2 and separate Python environments for Experiment 1 and the sensitivity studies, and for Experiments 2–4.

The image targets Linux AMD64 systems. NVIDIA GPU execution requires a compatible Linux host and Docker GPU support. CPU execution is also available for supported experimental commands.

### Download the Docker Image

```bash
docker pull azizhalq/pftl-phase2:latest
```

### Reproduce Table 13

```bash
docker run --rm azizhalq/pftl-phase2:latest phase2-run table4
```

On Apple Silicon systems, explicitly select the AMD64 platform:

```bash
docker run --rm --platform linux/amd64 \
  azizhalq/pftl-phase2:latest phase2-run table4
```

### Build the Image from Source

First, download and extract `datasets.zip` as described above.

From the repository root:

```bash
docker buildx build \
  --platform linux/amd64 \
  --load \
  -f Dockerfile.phase2 \
  -t pftl-phase2:revised .
```

### Check GPU Visibility

On a compatible Linux NVIDIA host:

```bash
docker run --rm --gpus all \
  pftl-phase2:revised phase2-run studies gpu-check
```

### Run an Individual Experiment

The following example runs Experiment 3 with FedProto, ten matched training seeds, and 50 communication rounds.

It assumes the required datasets have been extracted and the corresponding fixed-split artifacts are available.

```bash
mkdir -p docker_results

docker run --rm --gpus all --shm-size=8g \
  -v "$PWD/datasets:/data:ro" \
  -v "$PWD/phase_two:/splits:ro" \
  -v "$PWD/docker_results:/results" \
  pftl-phase2:revised phase2-run 3 FedProto \
  --seed 32 123 12 999 308 5 77 45 101 190 \
  --rounds 50 \
  --tag matched10_comparison \
  --execute --resume
```

The entrypoint verifies the existing fixed-split artifacts before training. The results directory is mounted separately to preserve experimental outputs outside the container.

The Docker configuration files are:

- `Dockerfile.phase2`
- `Dockerfile.phase2.dockerignore`
- `phase2-entrypoint.sh`

Additional instructions are available in [Phase2_Docker_Recipe/README_Docker.md](Phase2_Docker_Recipe/README_Docker.md).

## Source and Result Provenance

The repository contains research implementations, experimental configurations, dataset preparation utilities, consolidated results, and container recipes accompanying the manuscript revision.

Historical collection inventories, including `SOURCE_COLLECTION_MANIFEST.tsv`, `PHASE_TWO_SOURCE_COMPARISON.tsv`, and `COLLECTION_CHECKS.md`, document earlier source collection stages and should not be interpreted as inventories of subsequent repository updates.

For reproducibility, use the experiment-specific configurations, dataset versions, dependency requirements, random seeds, and communication rounds associated with the reported results.

## Supplementary Materials

Detailed experimental protocols, statistical analyses, additional results, and methodological discussions are provided in the three supplementary materials accompanying the manuscript:

- Supplementary Material Phase One.
- Supplementary Material Phase Two.
- Supplementary Material Phase Three.

These materials should be consulted together with the corresponding experimental implementations and result files.
