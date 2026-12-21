# Personalized Federated Transfer Learning (PFTL)

Research code accompanying the manuscript:

**Personalized Federated Transfer Learning for Intrusion Detection across Networks with Heterogeneous Feature Spaces, Model Architectures, and Label Spaces**

PFTL supports collaborative intrusion detection across heterogeneous networks while retaining client-specific models. Each client maintains private model components and exchanges only the parameters of a compact shared representation. An adaptive personalization mechanism and a validation-based acceptance gate regulate the incorporation of transferred knowledge.

This repository contains experimental implementations, baseline methods, sensitivity studies, statistical analysis utilities, datasets, experimental results, and container configurations accompanying the revised manuscript.

## Quick Start — Reproduce Experiment 4 (Table 13)

Prebuilt Docker images are available on Docker Hub:

https://hub.docker.com/r/azizhalq/pftl-phase2

### Supported Platforms

| Platform | Docker image | Execution |
|---|---|---|
| Linux AMD64 (Intel/AMD) | `azizhalq/pftl-phase2:latest` | CPU or NVIDIA GPU |
| Apple Silicon ARM64 (M1/M2/M3/M4 and later) | `azizhalq/pftl-phase2:exp4-arm64` | Native ARM64 CPU |

Both images bundle the Experiment 4 dataset, experimental implementations, required dependencies, and fixed-split artifacts.

No separate Python installation, repository clone, or dataset download is required for this experiment.

### Option 1 — Linux AMD64 (CPU)

```bash
mkdir -p results

docker pull azizhalq/pftl-phase2:latest

docker run --rm \
  --platform linux/amd64 \
  --shm-size=2g \
  -v "$PWD/results:/results" \
  azizhalq/pftl-phase2:latest \
  phase2-run table4
```

### Option 2 — Linux AMD64 (NVIDIA GPU)

Requires a compatible NVIDIA GPU, driver, and NVIDIA Container Toolkit.

```bash
mkdir -p results

docker run --rm \
  --platform linux/amd64 \
  --gpus all \
  --shm-size=8g \
  -v "$PWD/results:/results" \
  azizhalq/pftl-phase2:latest \
  phase2-run table4
```

### Option 3 — Apple Silicon Mac (ARM64)

Install and start Docker Desktop before executing the following commands:

```bash
mkdir -p ~/PFTL_ARM64_Reviewer_Test

cd ~/PFTL_ARM64_Reviewer_Test

mkdir -p results

docker pull --platform linux/arm64 \
  azizhalq/pftl-phase2:exp4-arm64

docker run --rm \
  --platform linux/arm64 \
  --shm-size=2g \
  -v "$PWD/results:/results" \
  azizhalq/pftl-phase2:exp4-arm64 \
  phase2-run table4
```

The ARM64 image runs natively without AMD64 emulation and does not require an NVIDIA GPU.

### Experiment 4 Reproduction Protocol

| Configuration | Value |
|---|---|
| Methods | PFTL and FedProto |
| Clients | 5 |
| Matched training seeds | 20 |
| Communication rounds | 30 |
| Fixed data split seed | 42 |
| Total method-seed runs | 40 |
| TensorFlow | 2.16.2 |

The training seeds are:

```text
32, 123, 12, 999, 308, 5, 77, 45, 101, 190,
17, 42, 88, 202, 314, 512, 777, 888, 2026, 4096
```

The entrypoint verifies the existing fixed-split artifacts before training.

### Output and Resumption

Experimental outputs are saved outside the container under:

```text
results/Experiment4/paper_exp4/
```

The same command can be executed again with the same mounted results directory to resume completed and remaining runs according to the batch runner's resume mechanism.

Execution time depends on the hardware and available computational resources.

### Reproducibility Verification

- The AMD64 image has passed environment verification on GitHub Actions.
- The ARM64 image has passed native TensorFlow execution, fixed-split verification, and a one-round PFTL training smoke test.
- Full end-to-end reproduction using the published images remains under evaluation.
- Numerical differences may arise across CPU and GPU hardware and software environments.
- The generated statistical summaries should be checked against the manuscript's specified statistical protocol.

The ARM64 image is dedicated to Experiment 4, whereas the AMD64 image provides the broader Phase Two environment.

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
| `Dockerfile.phase2` | AMD64 Phase Two Docker build recipe. |
| `Dockerfile.exp4.arm64` | Native ARM64 Experiment 4 Docker build recipe. |
| `phase2-entrypoint.sh` | Container experiment execution entrypoint. |

## Dataset Download and Preparation

The experimental datasets are distributed as a compressed archive, `datasets.zip`, managed using Git Large File Storage (Git LFS).

For experiments outside the bundled Experiment 4 Docker environment, clone the repository and download the dataset archive.

```bash
git lfs install

GIT_LFS_SKIP_SMUDGE=1 git clone \
  https://github.com/AzizahAlq/PFTL.git

cd PFTL

git lfs pull --include="datasets.zip"

unzip datasets.zip
```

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

### Reference Results — Experiment 4 (Table 13)

For Experiment 4, the overall comparison uses 20 matched training seeds. The reported significance test is the two-sided Wilcoxon signed-rank test, while the confidence interval for the mean paired difference is calculated using the Student's t-distribution.

The original Experiment 4 results produce the following overall Macro-F1 statistics:

| Metric | Reference value |
|---|---:|
| PFTL Macro-F1 | 0.9256 |
| FedProto Macro-F1 | 0.9096 |
| Mean paired difference | 0.0160 |
| 95% confidence interval | [-0.0056, 0.0376] |
| Cohen's dz | 0.3473 |
| Wilcoxon p-value | 0.0696 |

These values are reference results from the original experimental evaluation, rather than newly verified outputs from the published ARM64 image.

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

The AMD64 container recipe uses TensorFlow 2.16.2 and separate Python environments for Experiment 1 and the sensitivity studies, and for Experiments 2–4.

The native ARM64 container is specifically configured for Experiment 4 CPU execution.

### Published Docker Images

| Tag | Platform | Scope |
|---|---|---|
| `latest` | Linux AMD64 | Phase Two |
| `tf2.16.2` | Linux AMD64 | Earlier Phase Two image |
| `exp4-arm64` | Linux ARM64 | Experiment 4 |

Use `latest` or `exp4-arm64`, as appropriate for the host architecture, for the updated Experiment 4 reproduction workflow.

Docker Hub:

https://hub.docker.com/r/azizhalq/pftl-phase2

### Build the AMD64 Image from Source

First, download and extract `datasets.zip` as described above.

From the repository root:

```bash
docker buildx build \
  --platform linux/amd64 \
  --load \
  -f Dockerfile.phase2 \
  -t pftl-phase2:revised .
```

### Build the ARM64 Image from Source

From the repository root, after extracting the required datasets:

```bash
docker buildx build \
  --platform linux/arm64 \
  --load \
  -f Dockerfile.exp4.arm64 \
  -t pftl-phase2:exp4-arm64 .
```

### Check GPU Visibility

On a compatible Linux NVIDIA host:

```bash
docker run --rm --gpus all \
  pftl-phase2:revised \
  phase2-run studies gpu-check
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
  pftl-phase2:revised \
  phase2-run 3 FedProto \
  --seed 32 123 12 999 308 5 77 45 101 190 \
  --rounds 50 \
  --tag matched10_comparison \
  --execute --resume
```

The entrypoint verifies the existing fixed-split artifacts before training. The results directory is mounted separately to preserve experimental outputs outside the container.

### Docker Configuration Files

- [Dockerfile.phase2](Dockerfile.phase2)
- [Dockerfile.phase2.dockerignore](Dockerfile.phase2.dockerignore)
- [Dockerfile.exp4.arm64](Dockerfile.exp4.arm64)
- [Dockerfile.exp4.arm64.dockerignore](Dockerfile.exp4.arm64.dockerignore)
- [phase2-entrypoint.sh](phase2-entrypoint.sh)

Additional instructions are available in [Phase2_Docker_Recipe/README_Docker.md](Phase2_Docker_Recipe/README_Docker.md).

## Automated Reproducibility with GitHub Actions

GitHub Actions workflows are provided for Docker environment verification and automated Experiment 4 reproduction.

Visit:

https://github.com/AzizahAlq/PFTL/actions

The full reproduction workflow can be launched manually from the Actions tab.

When successfully uploaded by the workflow, experimental outputs are available as downloadable workflow artifacts.

Workflow completion depends on the available runner resources and execution time limits.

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
