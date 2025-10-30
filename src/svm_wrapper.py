# # # src/svm_wrapper.py
# # import numpy as np
# # from sklearn.svm import SVC
# # from sklearn.model_selection import StratifiedKFold
# # from sklearn.metrics import f1_score, classification_report, confusion_matrix
# # import joblib
# # import os
# # from sklearn.preprocessing import label_binarize

# # def fitness_cv(X, y, x_vec, cv=5, seed=42):
# #     """
# #     x_vec: [log10C, log10gamma]
# #     returns mean macro F1 across cv folds
# #     """
# #     C = 10.0 ** x_vec[0]
# #     gamma = 10.0 ** x_vec[1]
# #     clf = SVC(C=C, kernel='rbf', gamma=gamma,
# #               probability=True, class_weight='balanced', random_state=seed)
# #     skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
# #     f1s = []
# #     for train_idx, val_idx in skf.split(X, y):
# #         clf.fit(X[train_idx], y[train_idx])
# #         preds = clf.predict(X[val_idx])
# #         f1s.append(f1_score(y[val_idx], preds, average='macro'))
# #     return float(np.mean(f1s))

# # def train_final(X_train, y_train, C, gamma):
# #     clf = SVC(C=C, kernel='rbf', gamma=gamma, probability=True, class_weight='balanced')
# #     clf.fit(X_train, y_train)
# #     return clf

# # def evaluate_model(clf, X_test, y_test, labels=None):
# #     preds = clf.predict(X_test)
# #     report = classification_report(y_test, preds, output_dict=True, zero_division=0)
# #     cm = confusion_matrix(y_test, preds)
# #     return report, cm



# # src/svm_wrapper.py
# import os
# import numpy as np
# from sklearn.svm import SVC
# from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
# from sklearn.model_selection import train_test_split
# from collections import Counter
# import joblib


# def train_svm(X, y, C=1.0, gamma='scale', test_size=0.2, random_state=42, save_dir="experiments/logs"):
#     """
#     Trains an SVM classifier and evaluates its performance.
#     Returns accuracy, precision, recall, and f1-score.
#     """

#     os.makedirs(save_dir, exist_ok=True)

#     # ✅ FIX: Handle rare classes safely for small subsets
#     label_counts = Counter(y)
#     if min(label_counts.values()) < 2:
#         print("[WARN] Some classes have <2 samples. Stratify disabled for this split.")
#         stratify_opt = None
#     else:
#         stratify_opt = y

#     # Split dataset safely
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=test_size, random_state=random_state, stratify=stratify_opt
#     )

#     # Initialize and train SVM
#     model = SVC(C=C, gamma=gamma, kernel='rbf', random_state=random_state)
#     model.fit(X_train, y_train)

#     # Predict
#     y_pred = model.predict(X_test)

#     # Metrics
#     acc = accuracy_score(y_test, y_pred)
#     prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
#     rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
#     f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

#     # Save the trained model
#     model_path = os.path.join(save_dir, f"svm_model_C{C}_gamma{gamma}.joblib")
#     joblib.dump(model, model_path)

#     return {
#         "C": C,
#         "gamma": gamma,
#         "accuracy": acc,
#         "precision": prec,
#         "recall": rec,
#         "f1": f1,
#         "model_path": model_path
#     }


# # --------------------------------------------------------------------
# # Quick test (run directly)
# # --------------------------------------------------------------------
# if __name__ == "__main__":
#     import joblib
#     from data_loader import load_nsl_kdd
#     from preprocess import fit_preprocessors, transform
#     from sklearn.preprocessing import LabelEncoder

#     base = os.path.join("data", "NSL-KDD")
#     tr, te = load_nsl_kdd(
#         os.path.join(base, "KDDTrain+.txt"),
#         os.path.join(base, "KDDTest+.txt")
#     )

#     # Ensure single label column
#     if 'f41' in tr.columns:
#         tr.rename(columns={'f41': 'label'}, inplace=True)
#     tr = tr.loc[:, ~tr.columns.duplicated()]

#     # Define categorical columns
#     cat_cols = ['f1', 'f2', 'f3']

#     # Fit preprocessors
#     encoders, scaler = fit_preprocessors(tr, categorical_cols=cat_cols)
#     X, y, feats = transform(tr, categorical_cols=cat_cols, encoders=encoders, scaler=scaler)

#     # Encode string labels
#     le = LabelEncoder()
#     y_enc = le.fit_transform(y)

#     # Save label encoder
#     os.makedirs("experiments/preprocessors", exist_ok=True)
#     joblib.dump(le, "experiments/preprocessors/le_label.joblib")

#     # ✅ Run SVM test
#     print("\n[INFO] Training and evaluating SVM...")
#     result = train_svm(X[:5000], y_enc[:5000], C=1.0, gamma=0.01)
#     print("\nSVM Training Completed ✅")
#     for k, v in result.items():
#         print(f"{k}: {v}")



## 3rd version
# src/svm_wrapper.py
import os
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split, StratifiedKFold
from collections import Counter
import joblib


def train_svm(X, y, C=1.0, gamma='scale', test_size=0.2, random_state=42, save_dir="experiments/logs"):
    """
    Trains an SVM classifier and evaluates its performance.
    Returns a dict with metrics and model_path.
    """
    os.makedirs(save_dir, exist_ok=True)

    # Handle rare classes safely for small subsets
    label_counts = Counter(y)
    if min(label_counts.values()) < 2:
        print("[WARN] Some classes have <2 samples. Stratify disabled for this split.")
        stratify_opt = None
    else:
        stratify_opt = y

    # Split dataset safely
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_opt
    )

    model = SVC(C=C, gamma=gamma, kernel='rbf', probability=False, random_state=random_state)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    model_path = os.path.join(save_dir, f"svm_model_C{C}_gamma{gamma}.joblib")
    joblib.dump(model, model_path)

    return {
        "C": C,
        "gamma": gamma,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "model_path": model_path
    }


def fitness_cv(X, y, log_params, cv=5, seed=42):
    """
    Cross-validated fitness function for optimizer.
    log_params: [log10(C), log10(gamma)]
    Returns mean weighted-F1 across folds.
    """
    logC, logGamma = log_params
    C = 10 ** logC
    gamma = 10 ** logGamma

    kf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    scores = []
    for train_idx, val_idx in kf.split(X, y):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        clf = SVC(C=C, gamma=gamma, kernel='rbf', random_state=seed)
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_val)
        scores.append(f1_score(y_val, y_pred, average="weighted"))
    return np.mean(scores)


def train_final(X, y, C, gamma, save_dir="experiments/final_model"):
    """
    Train final SVM on entire training set and save to disk.
    Returns trained classifier and path.
    """
    os.makedirs(save_dir, exist_ok=True)
    clf = SVC(C=C, gamma=gamma, kernel='rbf', probability=False)
    clf.fit(X, y)
    path = os.path.join(save_dir, f"svm_final_C{C:.6f}_gamma{gamma:.6f}.joblib")
    joblib.dump(clf, path)
    print(f"[INFO] Final SVM saved → {path}")
    return clf, path


# Quick manual test remains unchanged (you can keep your earlier test code if you want)

