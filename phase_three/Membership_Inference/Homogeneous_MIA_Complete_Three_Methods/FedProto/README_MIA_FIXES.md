# FedProto homogeneous MIA fixes

- Nine launchers import local `fedproto_client_CNN`.
- Removed absent `privacy_property` import; PIA is disabled and attempting to enable it raises an explicit error.
- Fixed SLURM ROOT and log paths; `%1` ensures one seed runs at a time.
- Each array task has a distinct gRPC port.
- Runner validates nine MIA NPZ exports and exactly 50 round records per client.
- Member/test split disjointness is audited by positional indices (not cross-method sample-ID equivalence).

**Caution:** Do not overwrite existing `results/` directories. Check `STARTED` and `PASS` markers. First test with `sbatch --array=0 run_mia.slurm`. The `PASS` marker does not independently verify server-side final aggregation; review server logs.
