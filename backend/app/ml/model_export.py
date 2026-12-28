"""Download one fitted predictor. DataPilot never accepts serialized model uploads."""
import json
import pickle
import platform
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from sklearn.pipeline import Pipeline

from .prediction import get_record


def export_model(key):
    p = get_record(key)
    packages = {name: version(name) for name in (
        "numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl"
    )}
    metadata = {
        "format": 1, "model": p.name, "target": p.target, "task": p.task,
        "training_rows": p.training_rows, "fields": p.fields, "target_range": p.bounds,
        "classes": list(map(str, getattr(p.model, "classes_", []))),
        "python": platform.python_version(), "packages": packages,
    }
    example = {field["name"]: field["default"] for field in p.fields}
    pipeline = Pipeline([("preprocessing", p.transformer), ("model", p.model)])
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED, compresslevel=3) as z:
        with z.open("model.pkl", "w") as stream:
            pickle.dump(pipeline, stream, protocol=5)
        for filename, obj in (("metadata.json", metadata), ("input.json", example)):
            z.writestr(filename, json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))
        z.writestr("requirements.txt", "".join(f"{k}=={v}\n" for k, v in packages.items()))
        z.write(Path(__file__).with_name("inference.py"), "inference.py")
        z.write(Path(__file__).with_name("offline.py"), "predict.py")
        z.writestr("README.txt", f"""DataPilot | Run your fitted model offline

Only run an unchanged export you created and trust. Python scripts and pickle files
can execute code. Keep this folder private. It contains learned parameters, class
labels, category values, and training statistics. The server expiry does not delete it.

Use Python {metadata['python']} and the original environment, or create a virtual
environment with matching packages. In the extracted directory run

    python -m pip install -r requirements.txt
    python predict.py --trusted

Edit input.json to try a different row, or run python predict.py --trusted row.json.
Use exactly the fields in metadata.json, JSON numbers and listed category strings.
The example uses training defaults. The script prints JSON with the prediction,
any numeric fields outside training ranges, and class probabilities where available.
Probabilities may be poorly calibrated. A range warning indicates extrapolation.
No DataPilot server, original dataset, or retraining is needed.

model.pkl is a fitted scikit-learn Pipeline with preprocessing and model steps.
Keep the files together. The version check helps avoid compatibility errors and
does not establish file authenticity. Test metrics and explanations stay in DataPilot.
""")
    return buffer.getvalue()
