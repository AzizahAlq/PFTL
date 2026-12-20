# PFTL MIA logging aligned to FedProto

This update changes **logging only**, not PFTL training, attacks, sample selection or aggregation.

## Generate CSVs from existing runs (no retraining)

```bash
cd /nfs/aalqahtani/PFTL/phase_three/Experiment5_PFTL_Membership_Inference
python scripts/summarize_results.py
```

Each `results/seed_N/clientK/clientK_mia.json` produces a corresponding `clientK_mia_metrics.csv` with exactly the FedProto columns: `seed,client,attack,auc,auc_ci_lo,auc_ci_hi,tpr_at_1pct_fpr,tpr_at_0_1pct_fpr,advantage,n_members,n_nonmembers`. The PFTL-specific five attack names remain unchanged.

The `analysis/` directory includes `pftl_mia_all_seeds.csv`, `pftl_mia_summary.csv` (now same columns as FedProto's summary), `pftl_mia_detailed_summary.csv` (original richer summary), `pftl_mia_coverage.csv`, `pftl_mia_overall_summary.csv`, `pftl_mia_seed_summary.csv`, and `pftl_ids_fpr_all_seeds.csv` when available.

`run_one.sh` automatically generates the per-client CSV files for a completed seed, and `run_all.sh` produces a consolidated report after the batch.

**Important:** Attack names and access assumptions differ between FedProto and PFTL. Only A0 black-box loss has a potentially similar meaning, and even that requires checking matched sampling, training and scoring definitions. Do not interpret different attack families as directly paired.

The provided archive contains only the runs present in the uploaded PFTL project; missing seeds are not fabricated.
