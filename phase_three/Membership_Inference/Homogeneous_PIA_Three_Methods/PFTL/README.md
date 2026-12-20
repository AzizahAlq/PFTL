# PFTL Homogeneous Property Inference — CIC-IDS-2017

Adapted from the uploaded `FPTL_Property_Inference(1).zip`, retaining its server, privacy partition, aggregation/gate stages, and analysis design.

- 9 homogeneous CNN clients, `cic2017_client01.csv` through `cic2017_client09.csv`.
- Label space: BENIGN, DoS Hulk, DDoS, PortScan, DoS GoldenEye, FTP-Patator, DoS slowloris, DoS Slowhttptest.
- DDoS = class 2. Target property is applied to client1 TRAIN data only.
- Property 0: 5% DDoS (100/2000); property 1: 15% DDoS (300/2000).
- Independent shadow vs heldout record pools, with seed-specific resampling within each pool.
- Original validation/test data left unchanged. Fixed `DATA_SPLIT_SEED=42`.
- Mean, median, trimmed mean; gate on/off; default 20 seeds inherited from source.
- Default port 50061 (verify free). No existing experiment results included.

## Run
```bash
cd /nfs/aalqahtani/PFTL/phase_three/Property_Inference/PFTL_Homogeneous_Property_Inference
source ~/venv/bin/activate
python -m py_compile code/*.py
lsof -nP -iTCP:50061 -sTCP:LISTEN
SEEDS="64" NUM_ROUNDS=2 DATA_SPLIT_SEED=42 bash run_all.sh
```
For a full run, omit the SEEDS and NUM_ROUNDS overrides. Note the short smoke run writes PASS files for the tested configuration; use a separate clean copy or remove ONLY smoke-test results before the full run.

## Limitations and verification
This archive has passed Python syntax checks but has NOT been executed against your server datasets, dependencies, or gRPC services. The original project's model, training logic, and launcher were retained, so inspect first-run server/client logs. Check that all 9 datasets exist and have exactly the eight expected class names. Verify enough DDoS and non-DDoS records in client1's train partition for both shadow and heldout pools. Shadow and heldout pools are disjoint, but records may be reused across different seeds within each pool. Do not claim independence across seeds.
