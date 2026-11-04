"""Run batch inference on raw DICOMs or preprocessed patient images."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        '--raw-image-dir', type=Path,
        help='DICOM root containing patient/AP and patient/LAT folders (default: data/raw).',
    )
    inputs.add_argument(
        '--processed-input-dir', type=Path,
        help='Use existing cropped images under patient folders and skip masking/cropping.',
    )
    parser.add_argument(
        '--processed-image-dir', type=Path,
        help='Directory for cropped images from DICOMs (default: data/processed).',
    )
    parser.add_argument(
        '--generated-dir', type=Path,
        help='Directory for original PNGs and masks (default: data/generated).',
    )
    parser.add_argument(
        '--output-dir', type=Path,
        help='Directory for summary.xlsx and optional evaluation reports (default: outputs).',
    )
    parser.add_argument(
        '--labels', type=Path,
        help='Optional JSON labels for evaluation: [{"ID": "subject001", "label": 0}, ...].',
    )
    return parser


def load_processed_images(image_dir):
    from PIL import Image

    image_dict = defaultdict(list)
    for patient_path in sorted(image_dir.iterdir()):
        if not patient_path.is_dir():
            continue
        for image_path in sorted(patient_path.iterdir()):
            if not image_path.is_file() or image_path.stem.lower().endswith('_mask'):
                continue
            if image_path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.bmp', '.gif'}:
                continue
            with Image.open(image_path) as image:
                image_dict[patient_path.name].append(image.copy())
    return dict(image_dict)


def save_predictions_to_excel(
    ap_predictions, lat_predictions, multi_predictions, ensemble_predictions,
    label_json, save_path,
):
    import pandas as pd

    if isinstance(label_json, (str, Path)):
        with open(label_json, encoding='utf-8') as file:
            label_json = json.load(file)
    id_to_gt = None if label_json is None else {
        item['ID']: int(item['label']) for item in label_json
    }
    all_ids = (
        set(ap_predictions) & set(lat_predictions)
        & set(multi_predictions) & set(ensemble_predictions)
    )
    if id_to_gt is not None:
        all_ids &= set(id_to_gt)

    columns = ['ID'] + (['GT'] if id_to_gt is not None else [])
    for model_type in ('AP', 'LAT', 'MultiView', 'Ensemble'):
        columns.extend([f'{model_type}_Pred', f'{model_type}_Prob'])
    rows = []
    for patient_id in sorted(all_ids):
        row = {'ID': patient_id}
        if id_to_gt is not None:
            row['GT'] = id_to_gt[patient_id]
        for model_type, predictions in (
            ('AP', ap_predictions), ('LAT', lat_predictions),
            ('MultiView', multi_predictions), ('Ensemble', ensemble_predictions),
        ):
            row[f'{model_type}_Pred'] = predictions[patient_id]['pred']
            row[f'{model_type}_Prob'] = predictions[patient_id]['prob']
        rows.append(row)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_excel(save_path, index=False)
    print(f'[INFO] Prediction results saved to: {save_path}')


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    from src.utils import config
    from src import EnsemblePrediction, MaskingCrop, MultiViewPrediction, SingleViewPrediction

    raw_image_dir = args.raw_image_dir or config.INPUT_DIR
    processed_image_dir = args.processed_image_dir or config.PROCESSED_DIR
    generated_dir = args.generated_dir or config.GENERATED_DIR
    output_dir = args.output_dir or config.OUTPUT_BASE
    input_dir = args.processed_input_dir or raw_image_dir
    if not input_dir.is_dir():
        parser.error(f'Input directory does not exist: {input_dir}')
    labels = None
    if args.labels is not None:
        if not args.labels.is_file():
            parser.error(f'Label file does not exist: {args.labels}')
        with args.labels.open(encoding='utf-8') as file:
            labels = json.load(file)

    if args.processed_input_dir is not None:
        image_dict = load_processed_images(args.processed_input_dir)
    else:
        image_dict = MaskingCrop.run(
            image_dir=str(raw_image_dir), save_dir=str(processed_image_dir),
            gen_dir=str(generated_dir),
        )
    if not image_dict:
        parser.error(f'No images were processed from: {input_dir}')

    ap_predictions, lat_predictions = SingleViewPrediction.run(image_dict=image_dict)
    multi_predictions = MultiViewPrediction.run(image_dict=image_dict)
    ensemble_predictions = EnsemblePrediction.run(image_dict=image_dict)
    save_predictions_to_excel(
        ap_predictions, lat_predictions, multi_predictions, ensemble_predictions,
        labels, output_dir / 'summary.xlsx',
    )

    if labels is not None:
        from src.eval.metrics import (
            plot_classification_report, plot_confusion_matrix, plot_roc_auc,
        )
        result_path = str(output_dir / 'evaluation')
        for model_type, predictions in (
            ('AP', ap_predictions), ('LAT', lat_predictions),
            ('Multiview', multi_predictions), ('Ensemble', ensemble_predictions),
        ):
            print(f'======{model_type} MODEL======')
            plot_confusion_matrix(predictions, labels, result_path, model_type)
            plot_classification_report(predictions, labels, result_path, model_type)
            plot_roc_auc(predictions, labels, result_path, model_type)


if __name__ == '__main__':
    main()
