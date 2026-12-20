#!/usr/bin/env python3
"""Run the fixed 5/10/20/50-round FedAvg property-inference protocol."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True,
                        help="Fedavg_Homogeneous_Property_Inference directory")
    parser.add_argument("--target-client", default="client1")
    parser.add_argument("--rounds", nargs="+", type=int, default=[5, 10, 20, 50])
    args = parser.parse_args()
    script = Path(__file__).with_name("evaluate_property_inference.py")
    for count in args.rounds:
        print(f"\n=== Evaluating first {count} rounds ===", flush=True)
        subprocess.run([
            sys.executable, str(script), "--root", str(args.root),
            "--target-client", args.target_client, "--first-rounds", str(count),
            "--output", f"property_analysis/rounds_{count}",
        ], check=True)


if __name__ == "__main__":
    main()
