import os
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import layers, models

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc
)

ID_TO_AAMI = {0: "N", 1: "S", 2: "V", 3: "F", 4: "Q"}

def make_model(input_shape, num_classes=5):
    inp = layers.Input(shape=input_shape)
    x = layers.Conv1D(32, 7, padding="same")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling1D(2)(x)

    x = layers.Conv1D(64, 5, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling1D(2)(x)

    x = layers.Conv1D(128, 5, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inp, out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def save_confusion_matrix(cm, labels, out_path):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm)
    plt.title("Confusion Matrix (ECG AAMI)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(range(len(labels)), labels)
    plt.yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def clinical_metrics_from_cm(cm, labels):
    # Sensitivity/Specificity per class (one-vs-rest)
    rows = []
    total = cm.sum()
    for i, lab in enumerate(labels):
        TP = cm[i, i]
        FN = cm[i, :].sum() - TP
        FP = cm[:, i].sum() - TP
        TN = total - (TP + FN + FP)

        sens = TP / (TP + FN + 1e-12)
        spec = TN / (TN + FP + 1e-12)

        rows.append({
            "class": lab,
            "TP": int(TP), "FP": int(FP), "FN": int(FN), "TN": int(TN),
            "sensitivity": float(sens),
            "specificity": float(spec)
        })
    return pd.DataFrame(rows)

def plot_history(history, out_dir: Path):
    # accuracy
    plt.figure()
    plt.plot(history.history["accuracy"], marker="o", label="Train")
    plt.plot(history.history["val_accuracy"], marker="o", label="Val")
    plt.title("Training vs Validation Accuracy (ECG)")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(out_dir / "accuracy.png", dpi=200)
    plt.close()

    # loss
    plt.figure()
    plt.plot(history.history["loss"], marker="o", label="Train")
    plt.plot(history.history["val_loss"], marker="o", label="Val")
    plt.title("Training vs Validation Loss (ECG)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(out_dir / "loss.png", dpi=200)
    plt.close()

def plot_roc_one_vs_rest(y_true, y_prob, labels, out_path):
    # One-vs-rest ROC curves
    plt.figure(figsize=(7, 6))
    for i, lab in enumerate(labels):
        y_bin = (y_true == i).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{lab} (AUC={roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--", label="Chance")
    plt.title("ROC Curves (One-vs-Rest) — ECG AAMI")
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Sensitivity)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data_processed", help="Folder containing X.npy and y.npy")
    ap.add_argument("--results", type=str, default="results", help="Output results folder")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)  # CPU-friendly batching
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_dir = Path(args.data)
    out_dir = Path(args.results)
    out_dir.mkdir(parents=True, exist_ok=True)

    X = np.load(data_dir / "X.npy")
    y = np.load(data_dir / "y.npy")

    # split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=args.seed, stratify=y
    )

    # class weights for imbalance
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}

    # save weight note
    weight_note = "\n".join([f"class {ID_TO_AAMI[k]}({k}) weight={v:.4f}" for k, v in class_weight.items()])
    (out_dir / "class_weight_note.txt").write_text(weight_note, encoding="utf-8")

    model = make_model(input_shape=X.shape[1:], num_classes=len(ID_TO_AAMI))

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5)
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1
    )

    # predictions
    y_prob = model.predict(X_val, batch_size=args.batch, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    labels = [ID_TO_AAMI[i] for i in range(len(ID_TO_AAMI))]
    cm = confusion_matrix(y_val, y_pred, labels=list(range(len(labels))))
    save_confusion_matrix(cm, labels, out_dir / "confusion_matrix.png")

    # classification report
    report_txt = classification_report(
        y_val, y_pred, target_names=labels, digits=4
    )
    (out_dir / "classification_report.txt").write_text(report_txt, encoding="utf-8")

    # clinical metrics
    clinical_df = clinical_metrics_from_cm(cm, labels)
    clinical_df.to_csv(out_dir / "clinical_metrics.csv", index=False)

    # ROC curves
    plot_roc_one_vs_rest(y_val, y_prob, labels, out_dir / "roc_curve.png")

    # history plots
    plot_history(history, out_dir)

    # save model
    model_path = out_dir / "ecg_aami_cnn.keras"
    model.save(model_path)

    # quick summary note (biomedical vibe)
    summary = []
    summary.append("ECG Arrhythmia Classification — AAMI 5-Class\n")
    summary.append("Model: 1D CNN (Beat-centered windows)\n")
    summary.append(f"Validation samples: {len(y_val)}\n")
    summary.append("\nClass weights used (to mitigate imbalance):\n")
    summary.append(weight_note + "\n")
    summary.append("\nSaved outputs:\n")
    summary.append(f"- {model_path}\n")
    summary.append(f"- accuracy.png, loss.png\n")
    summary.append(f"- confusion_matrix.png\n")
    summary.append(f"- roc_curve.png\n")
    summary.append(f"- classification_report.txt\n")
    summary.append(f"- clinical_metrics.csv\n")

    (out_dir / "technical_summary.txt").write_text("".join(summary), encoding="utf-8")

    print("\n[DONE] Training complete.")
    print(f"Model saved to: {model_path}")
    print(f"Results saved in: {out_dir}")

if __name__ == "__main__":
    main()