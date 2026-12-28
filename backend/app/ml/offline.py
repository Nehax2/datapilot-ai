"""Offline entry point for a trusted DataPilot export. Run as predict.py."""
import argparse
import json
import pickle
import sys
from importlib.metadata import version
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trusted", action="store_true",
                        help="Only for your own trusted export. Pickle can execute code.")
    parser.add_argument("row", type=Path, nargs="?", default=root / "input.json")
    args = parser.parse_args()
    if not args.trusted:
        parser.error("Pickle can execute code. Use --trusted only for your own trusted export.")
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if list(sys.version_info[:2]) != list(map(int, meta["python"].split(".")[:2])):
        parser.error("Use Python " + meta["python"] + " for this model.")
    for package, expected in meta["packages"].items():
        if version(package) != expected:
            parser.error(f"Expected {package}=={expected}. Install requirements.txt first.")

    from inference import predict_row, validate_row
    import numpy as np

    inputs = json.loads(args.row.read_text(encoding="utf-8-sig"))
    row, warnings = validate_row(meta["fields"], inputs)
    with (root / "model.pkl").open("rb") as stream:
        pipeline = pickle.load(stream)
    with np.errstate(over="raise", invalid="raise"):
        result = predict_row(pipeline["preprocessing"], pipeline["model"],
                             meta["target_range"], row, warnings)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, ImportError, ArithmeticError, pickle.UnpicklingError) as exc:
        sys.exit(f"Prediction failed. {exc}")
