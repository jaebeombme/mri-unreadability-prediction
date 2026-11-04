"""Load classification labels keyed by the complete subject folder name."""


def load_subject_labels(path):
    import json
    from pathlib import Path
    import pandas as pd

    if Path(path).suffix.lower() == ".json":
        with open(path, encoding="utf-8") as stream:
            entries = json.load(stream)
        return {
            str(row["subject_id"] if "subject_id" in row else row["ID"]): int(row["label"])
            for row in entries
        }

    labels = pd.read_excel(
        path, dtype={"subject_id": str, "patient_id_scan_date": str},
    )
    id_column = (
        "subject_id" if "subject_id" in labels.columns else "patient_id_scan_date"
    )
    if id_column not in labels.columns or "label" not in labels.columns:
        raise ValueError("Labels must contain subject_id and label columns.")
    return dict(zip(labels[id_column].astype(str), labels["label"].astype(int)))
