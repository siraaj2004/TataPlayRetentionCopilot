"""Run the Tata Play Capstone end to end, from the repository root.

Usage:
    python run_project.py              # Parts A, B, C and D in order
    python run_project.py --part a     # Part A only
    python run_project.py --part b     # Part B only
    python run_project.py --part c     # Part C only
    python run_project.py --part d     # Part D only

The data-generation step is separate and must be run first:
    python generate_data.py

Part D's first run downloads the ONNX embedding model once
(about 80 MB, cached in ~/.cache/chroma afterwards); on a machine
where the library's own download cannot reach the internet, fetch
https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz
into ~/.cache/chroma/onnx_models/all-MiniLM-L6-v2/ and check its
SHA256 is 913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description="Run the Tata Play Capstone.")
    parser.add_argument("--part", choices=["a", "b", "c", "d", "all"],
                        default="all", help="which Part to run (default: all)")
    args = parser.parse_args()

    parts = ["a", "b", "c", "d"] if args.part == "all" else [args.part]
    for part in parts:
        if part == "a":
            from src.part_a_data_foundation import run_part_a
            print("\n########## Part A — Data Foundation ##########")
            run_part_a()
        elif part == "b":
            from src.part_b_churn_prediction import run_part_b
            print("\n########## Part B — Churn Prediction ##########")
            run_part_b()
        elif part == "c":
            from src.part_c_segmentation import run_part_c
            print("\n########## Part C — Segments and Revenue at Risk ##########")
            run_part_c()
        elif part == "d":
            from src.part_d_support_copilot import run_part_d
            print("\n########## Part D — Support Copilot ##########")
            run_part_d()
    print("\nrun_project.py done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
