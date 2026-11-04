"""
Single-case inference script.
Runs the full pipeline on one patient and saves all intermediate files.

Intermediate outputs saved:
  data/generated/original/{subject_id}/      <- uint16 PNG from DICOM
  data/generated/resize_mask/{subject_id}/   <- implant mask (resized to original resolution)
  data/processed/{subject_id}/               <- implant-cropped & 512x512 PNG (real world size: 24 cm x 24 cm)

Final prediction printed to stdout and saved to outputs/{subject_id}_result.json
"""

import os
import sys
import json
import argparse
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src import EnsemblePrediction, MaskingCrop, MultiViewPrediction, SingleViewPrediction
from src.utils import config


def main(subject_id: str):
    # Expected raw input dir: data/raw/{subject_id}/AP/ and /LAT/
    raw_dir = config.INPUT_DIR
    patient_raw = raw_dir / subject_id
    if not patient_raw.is_dir():
        print(f"[ERROR] Raw data folder not found: {patient_raw}")
        print(f"        Create {patient_raw}/AP/ and {patient_raw}/LAT/ with the DICOM files.")
        sys.exit(1)

    gen_dir = config.GENERATED_DIR
    proc_dir = config.PROCESSED_DIR
    out_dir  = config.OUTPUT_BASE
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f" Patient : {subject_id}")
    print(f" Raw dir : {patient_raw}")
    print(f"{'='*60}\n")

    # Step 1: Masking & Crop
    print("[Step 1] Running masking model & crop ...")
    image_dict = MaskingCrop.run(
        image_dir=str(raw_dir),
        save_dir=str(proc_dir),
        gen_dir=str(gen_dir),
        subject_id=subject_id,
    )

    if not image_dict:
        print("[ERROR] No images were processed. Check the DICOM files.")
        sys.exit(1)

    print(f"\n  Saved original PNGs  : {gen_dir}/original/{subject_id}/")
    print(f"  Saved resized masks  : {gen_dir}/resize_mask/{subject_id}/")
    print(f"  Saved cropped images : {proc_dir}/{subject_id}/\n")

    # Step 2: Single-view predictions
    print("[Step 2] Running single-view models (AP / LAT) ...")
    ap_predictions, lat_predictions = SingleViewPrediction.run(image_dict=image_dict)

    # Step 3: Multi-view prediction
    print("\n[Step 3] Running multi-view model ...")
    multi_predictions = MultiViewPrediction.run(image_dict=image_dict)

    # Step 4: Ensemble prediction
    print("\n[Step 4] Running ensemble prediction ...")
    ensemble_predictions = EnsemblePrediction.run(image_dict=image_dict)

    # Print results
    print(f"\n{'='*60}")
    print(f" Results for: {subject_id}")
    print(f"{'='*60}")
    for pid in sorted(image_dict.keys()):
        ap  = ap_predictions.get(pid)
        lat = lat_predictions.get(pid)
        mv  = multi_predictions.get(pid)
        ens = ensemble_predictions.get(pid)

        print(f"\n  Patient ID : {pid}")
        if ap:
            label = "POSITIVE" if ap['pred'] == 1 else "NEGATIVE"
            print(f"  AP model   : {label}  (prob={ap['prob']:.1f}%)")
        if lat:
            label = "POSITIVE" if lat['pred'] == 1 else "NEGATIVE"
            print(f"  LAT model  : {label}  (prob={lat['prob']:.1f}%)")
        if mv:
            label = "POSITIVE" if mv['pred'] == 1 else "NEGATIVE"
            print(f"  MultiView  : {label}  (prob={mv['prob']:.1f}%)")
        if ens:
            label = "POSITIVE" if ens['pred'] == 1 else "NEGATIVE"
            print(f"  Ensemble   : {label}  (prob={ens['prob']:.1f}%)")

    # Save results to JSON
    result = {
        pid: {
            "AP":        ap_predictions.get(pid),
            "LAT":       lat_predictions.get(pid),
            "MultiView": multi_predictions.get(pid),
            "Ensemble":  ensemble_predictions.get(pid),
        }
        for pid in sorted(image_dict.keys())
    }

    out_path = out_dir / f"{subject_id}_result.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=float)
    print(f"\n  JSON saved : {out_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="single-case inference")
    parser.add_argument(
        "--subject-id", "--patient", dest="subject_id",
        required=True,
        help="Subject folder name under data/raw/.",
    )
    args = parser.parse_args()
    main(args.subject_id)
