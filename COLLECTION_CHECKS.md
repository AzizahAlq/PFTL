# Collection checks

## Inventory

| Component | Files | Python files | Python files containing /Users/ |
|---|---:|---:|---:|
| phase_one | 103 | 87 | 55 |
| phase_two | 312 | 231 | 4 |
| phase_three | 509 | 365 | 14 |
| datasets | 7 | 2 | 0 |
| legacy_reference | 6 | 6 | 0 |

## Static validation

- Python files parsed: 691. Syntax failures: 0. Parser warnings: 10 (see below).
- Docker COPY references present: 11/11.
- All five Phase Two runner, fixed protocol, protobuf regeneration and README sets present.
- Shell syntax validation (bash -n): 6/6 selected launcher and regeneration scripts passed.
- Limited obvious-secret scan found no matching patterns in scanned source/config files; not a comprehensive security audit.
- No Python imports, training, GPU smoke tests, or Docker builds were executed here.

## Comparison

- Previous Mac versus image-extracted Phase Two source: 181 identical, 107 changed, 52 Mac-only, 24 Docker-only.
- Docker snapshot replaces the entire active phase_two tree. No conflicting local training files were merged.
- Root and recipe-folder Dockerfiles identical: True.
- Root and recipe-folder entrypoint scripts identical: True.
- Root and recipe-folder ignore files identical: False. Use root files for builds.
- Original Phase Three recovery manifest describes the original archive including omitted outputs. Root collection manifest describes retained files.

## Release blockers

- Latest GPU source and exact split artifacts still outstanding.
- Explicit jit_compile=False not detected in the six image-extracted studies clients. Confirm corrected versions against GPU runs.
- Raw datasets and generated results excluded; exact files and hashes required.
- Phase Three recovered code has not been verified against SLURM; original recovery README identifies its limitations.
- Mac-specific paths remain.
- Phase Two Docker image reported running on Mac; CUDA validation and rebuilding the combined repository remain outstanding.

## Parser warnings
- phase_three/Original_backup/phase_three/Label_Flipping/FedProto_Homogeneous_LabelFlipping/fedproto_client2_CNN.py: invalid escape sequence '\='
- phase_three/Recovered/Heterogeneous_MIA_FedProto/Fedproto_Membership_Inference/code/fedproto_client1_MLP.py: invalid escape sequence '\='
- phase_three/Recovered/Heterogeneous_MIA_FedProto/Fedproto_Membership_Inference/code/fedproto_client2_CNN.py: invalid escape sequence '\='
- phase_three/Recovered/Heterogeneous_MIA_FedProto/Fedproto_Membership_Inference/code/fedproto_client3_LSTM.py: invalid escape sequence '\='
- phase_three/Recovered/Heterogeneous_MIA_FedProto/Fedproto_Membership_Inference/original_code/fedproto_client1_MLP.py: invalid escape sequence '\='
- phase_three/Recovered/Heterogeneous_MIA_FedProto/Fedproto_Membership_Inference/original_code/fedproto_client2_CNN.py: invalid escape sequence '\='
- phase_three/Recovered/Heterogeneous_MIA_FedProto/Fedproto_Membership_Inference/original_code/fedproto_client3_LSTM.py: invalid escape sequence '\='
- phase_three/Recovered/Heterogeneous_PIA_FedProto/FedProto_Property_Inference/code/fedproto_client1_MLP.py: invalid escape sequence '\='
- phase_three/Recovered/Heterogeneous_PIA_FedProto/FedProto_Property_Inference/code/fedproto_client2_CNN.py: invalid escape sequence '\='
- phase_three/Recovered/Heterogeneous_PIA_FedProto/FedProto_Property_Inference/code/fedproto_client3_LSTM.py: invalid escape sequence '\='
