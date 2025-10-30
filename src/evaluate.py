# import os
# import numpy as np
# import joblib
# import pandas as pd
# from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
# from data_loader import load_nsl_kdd
# from preprocess import transform
# from sklearn.preprocessing import LabelEncoder


# def evaluate_model(model_path, test_path, preprocess_dir="experiments/preprocessors"):
#     """
#     Evaluate a saved SVM model on NSL-KDD test data.
#     Handles unseen labels in the test set gracefully.
#     """
#     print(f"[INFO] Loading model from {model_path}")
#     model = joblib.load(model_path)

#     print(f"[INFO] Loading preprocessors from {preprocess_dir}")
#     le_label = joblib.load(os.path.join(preprocess_dir, "le_label.joblib"))

#     # Load individual encoders (f1, f2, f3)
#     encoders = {}
#     for col in ["f1", "f2", "f3"]:
#         le_path = os.path.join(preprocess_dir, f"le_{col}.joblib")
#         if os.path.exists(le_path):
#             encoders[col] = joblib.load(le_path)
#         else:
#             print(f"[WARN] Encoder not found for {col}")

#     scaler_path = os.path.join(preprocess_dir, "scaler.joblib")
#     scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None

#     # -----------------------------------------------------------------
#     # Load and prepare test data
#     # -----------------------------------------------------------------
#     base = os.path.dirname(test_path)
#     train_path = os.path.join(base, "KDDTrain+.txt")
#     _, te = load_nsl_kdd(train_path, test_path)

#     if "f41" in te.columns:
#         te.rename(columns={"f41": "label"}, inplace=True)
#     te = te.loc[:, ~te.columns.duplicated()]

#     cat_cols = ["f1", "f2", "f3"]
#     X_test, y_test, _ = transform(te, categorical_cols=cat_cols, encoders=encoders, scaler=scaler)

#     if isinstance(y_test, pd.DataFrame):
#         y_test = y_test.iloc[:, 0]
#     if isinstance(y_test, np.ndarray) and y_test.ndim > 1:
#         y_test = y_test[:, 0]

#     # -----------------------------------------------------------------
#     # Handle unseen attack labels
#     # -----------------------------------------------------------------
#     if isinstance(y_test, np.ndarray):
#         y_test = pd.Series(y_test)
#     known_labels = set(le_label.classes_)
#     unknown_labels = set(y_test.unique()) - known_labels
#     if unknown_labels:
#         print(f"[WARN] Found unseen labels in test set: {unknown_labels}")
#         y_test = y_test.apply(lambda lbl: lbl if lbl in known_labels else "unknown")

#         # Add "unknown" to label encoder dynamically
#         le_label.classes_ = np.append(le_label.classes_, "unknown")

#     y_test_enc = le_label.transform(y_test)

#     # -----------------------------------------------------------------
#     # Evaluate
#     # -----------------------------------------------------------------
#     y_pred = model.predict(X_test)

#     acc = accuracy_score(y_test_enc, y_pred)
#     prec = precision_score(y_test_enc, y_pred, average="weighted", zero_division=0)
#     rec = recall_score(y_test_enc, y_pred, average="weighted", zero_division=0)
#     f1 = f1_score(y_test_enc, y_pred, average="weighted", zero_division=0)
#     cm = confusion_matrix(y_test_enc, y_pred)

#     print("\n📊 Evaluation Results on Test Data:")
#     print(f"Accuracy : {acc:.4f}")
#     print(f"Precision: {prec:.4f}")
#     print(f"Recall   : {rec:.4f}")
#     print(f"F1-score : {f1:.4f}")
#     print("\nConfusion Matrix:\n", cm)
#     print("\nDetailed Report:\n", classification_report(y_test_enc, y_pred))

#     os.makedirs("experiments/results", exist_ok=True)
#     pd.DataFrame({
#         "Metric": ["Accuracy", "Precision", "Recall", "F1-score"],
#         "Value": [acc, prec, rec, f1]
#     }).to_csv("experiments/results/evaluation_results.csv", index=False)
#     print("\n✅ Results saved to experiments/results/evaluation_results.csv")

#     return {
#         "accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "confusion_matrix": cm
#     }

# # ---------------------------------------------------------------------
# # Quick manual test
# # ---------------------------------------------------------------------
# if __name__ == "__main__":
#     import os

#     # ✅ Update these paths to match your actual folders
#     model_path = r"D:\FINAL_PROJECT\experiments\logs\svm_model_C73.41490762004776_gamma0.7836775363254614.joblib"
#     test_path = r"D:\FINAL_PROJECT\data\NSL-KDD\KDDTest+.txt"

#     print(f"[INFO] Using model: {model_path}")
#     print(f"[INFO] Using test data: {test_path}")

#     if os.path.exists(model_path) and os.path.exists(test_path):
#         evaluate_model(model_path, test_path)
#     else:
#         print("[ERROR] Model or test data not found.")
#         if not os.path.exists(model_path):
#             print("❌ Missing model:", model_path)
#         if not os.path.exists(test_path):
#             print("❌ Missing test data:", test_path)



## 3rd version

# src/evaluate.py
import os
import joblib
import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from data_loader import load_nsl_kdd
from preprocess import transform

# --------------------------------------------------------------------
# 🔧 Step 1: Recreate SafeLabelEncoder class before loading pickle
# --------------------------------------------------------------------
class SafeLabelEncoder(LabelEncoder):
    """Compatibility shim for older pickled encoders."""
    pass


# --------------------------------------------------------------------
# Safe loader for any encoder, even if pickled with SafeLabelEncoder
# --------------------------------------------------------------------
def safe_load_label_encoder(path):
    try:
        return joblib.load(path)
    except Exception as e:
        print(f"[WARN] joblib failed: {e}")
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception as e2:
            print(f"[ERROR] Could not load label encoder: {e2}")
            raise


# --------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------
def evaluate_model(model_path, test_path, preprocess_dir="experiments/preprocessors"):
    print(f"[INFO] Loading model from {model_path}")
    model = joblib.load(model_path)

    print(f"[INFO] Loading preprocessors from {preprocess_dir}")
    le_label_path = os.path.join(preprocess_dir, "le_label.joblib")
    le_label = safe_load_label_encoder(le_label_path)

    scaler = joblib.load(os.path.join(preprocess_dir, "scaler.joblib"))
    encoders_path = os.path.join(preprocess_dir, "encoders.joblib")
    encoders = joblib.load(encoders_path) if os.path.exists(encoders_path) else {}

    sel_idx_path = os.path.join(preprocess_dir, "feature_list_indices.joblib")
    sel_idx = joblib.load(sel_idx_path) if os.path.exists(sel_idx_path) else None

    base = os.path.dirname(test_path)
    tr, te = load_nsl_kdd(os.path.join(base, "KDDTrain+.txt"), test_path)

    if "f41" in te.columns:
        te.rename(columns={"f41": "label"}, inplace=True)
    te = te.loc[:, ~te.columns.duplicated()]

    cat_cols = [c for c in te.columns if te[c].dtype == "object" and c != "label"]
    X_test_full, y_test, feats = transform(te, categorical_cols=cat_cols, encoders=encoders, scaler=scaler)

    if sel_idx is not None:
        X_test = X_test_full[:, sel_idx]
    else:
        X_test = X_test_full

    try:
        y_test_enc = le_label.transform(y_test)
    except Exception as e:
        unseen = set(np.unique(y_test)) - set(le_label.classes_)
        print(f"[WARN] Unseen labels in test set: {unseen}")
        valid_idx = [i for i, y in enumerate(y_test) if y in le_label.classes_]
        X_test = X_test[valid_idx]
        y_test = np.array(y_test)[valid_idx]
        y_test_enc = le_label.transform(y_test)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test_enc, y_pred)
    prec = precision_score(y_test_enc, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test_enc, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test_enc, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_test_enc, y_pred)

    print("\n📊 Evaluation Results:")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print("\nConfusion Matrix:\n", cm)
    print("\nDetailed Report:\n", classification_report(y_test_enc, y_pred))

    os.makedirs("experiments/results", exist_ok=True)
    report_path = os.path.join("experiments/results", "evaluation_results.csv")
    pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1-score"],
        "Value": [acc, prec, rec, f1]
    }).to_csv(report_path, index=False)
    print(f"\n✅ Results saved → {report_path}")

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


# --------------------------------------------------------------------
# Entry
# --------------------------------------------------------------------
if __name__ == "__main__":
    model_dir = os.path.join("experiments", "final_model")
    models = [f for f in os.listdir(model_dir) if f.endswith(".joblib")] if os.path.exists(model_dir) else []
    if not models:
        print("[ERROR] No model found in experiments/final_model/")
    else:
        model_path = os.path.join(model_dir, sorted(models)[-1])
        test_path = os.path.join("data", "NSL-KDD", "KDDTest+.txt")
        evaluate_model(model_path, test_path)
