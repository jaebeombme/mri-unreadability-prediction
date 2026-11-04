"""Evaluation reports for saved classification training checkpoints."""
import json
import os

from sklearn.metrics import confusion_matrix, roc_auc_score
from src.eval.metrics import (
    plot_classification_report, plot_confusion_matrix, plot_roc_auc,
)


def evaluate_binary_predictions(predictions, labels, save_path, model_type, loss):
    """Print and save binary test metrics using the existing report/plot helpers."""
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    save_path = os.fspath(save_path)
    os.makedirs(save_path, exist_ok=True)
    id_to_label = {str(item['ID']): int(item['label']) for item in labels}
    y_true = [id_to_label[pid] for pid in predictions]
    y_pred = [item['pred'] for item in predictions.values()]
    y_prob = [item['prob'] / 100 for item in predictions.values()]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    summary = {
        'samples': len(y_true), 'loss': float(loss),
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'sensitivity': float(tp / (tp + fn)) if tp + fn else 0.0,
        'specificity': float(tn / (tn + fp)) if tn + fp else 0.0,
        'ppv': float(tp / (tp + fp)) if tp + fp else 0.0,
        'npv': float(tn / (tn + fn)) if tn + fn else 0.0,
        'roc_auc': float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) == 2 else None,
    }
    plot_confusion_matrix(predictions, labels, save_path, model_type)
    plot_classification_report(predictions, labels, save_path, model_type)
    if summary['roc_auc'] is not None:
        plot_roc_auc(predictions, labels, save_path, model_type)
    print(f"\n[Evaluation metrics] {model_type}")
    for name, key in (("Sensitivity", "sensitivity"), ("Specificity", "specificity"),
                      ("PPV", "ppv"), ("NPV", "npv"), ("Acc", "accuracy"),
                      ("F1-score", "f1"), ("AUC-ROC", "roc_auc")):
        value = summary[key]
        print(f"{name}: {value:.4f}" if value is not None else f"{name}: N/A")
    for filename, data in ((f'metrics_{model_type}.json', summary),
                           (f'predictions_{model_type}.json', predictions)):
        with open(os.path.join(save_path, filename), 'w', encoding='utf-8') as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
    return summary
