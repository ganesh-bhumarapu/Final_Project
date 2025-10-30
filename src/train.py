# # src/train.py
# import argparse
# import numpy as np
# import os
# from data_loader import load_nsl_kdd, sample_check
# from preprocess import fit_preprocessors, transform, simple_label_map
# from feature_selection import select_paper_features
# from svm_wrapper import fitness_cv, train_final
# from src.hc_csa_hybrid import run_hc_csa
# from utils import save_json, save_model, timestamp
# import joblib

# def prepare_data_nsl(base_dir="data/NSL-KDD", use_paper_features=True):
#     train_p = os.path.join(base_dir, "KDDTrain+.txt")
#     test_p = os.path.join(base_dir, "KDDTest+.txt")
#     tr, te = load_nsl_kdd(train_p, test_p)
#     # identify categorical columns by name heuristics; if you used our generic names f1..f41, adjust:
#     # for NSL-KDD typical categorical cols: protocol_type (3), service (4), flag (5) depending on header used.
#     # Here, try to detect non-numeric columns:
#     cat_cols = [c for c in tr.columns if tr[c].dtype == 'object' and c != 'label']
#     # fit encoders + scaler on train (only)
#     encoders, scaler = fit_preprocessors(tr, categorical_cols=cat_cols, save_dir="experiments/preprocessors")
#     Xtr_all, ytr, features = transform(tr, categorical_cols=cat_cols, encoders=encoders, scaler=scaler)
#     Xte_all, yte, _ = transform(te, categorical_cols=cat_cols, encoders=encoders, scaler=scaler)
#     if use_paper_features:
#         Xtr, idx = select_paper_features(Xtr_all, dataset="nsl")
#         Xte = Xte_all[:, idx]
#     else:
#         Xtr, Xte = Xtr_all, Xte_all
#     # map labels to ints
#     mapping = simple_label_map(tr['label'])
#     ytr_num = np.array([mapping[l] for l in tr['label']])
#     yte_num = np.array([mapping[l] for l in te['label']])
#     return Xtr, ytr_num, Xte, yte_num, mapping

# def main(args):
#     Xtr, ytr, Xte, yte, mapping = prepare_data_nsl(use_paper_features=args.use_paper_features)
#     # define bounds for log10C and log10gamma
#     bounds = [(-3, 3), (-4, 1)]
#     def fit_fn(x):
#         return fitness_cv(Xtr, ytr, x, cv=args.cv_folds, seed=args.seed)
#     if args.optimizer == "hc_csa":
#         best, best_fit, history = run_hc_csa(fit_fn, dim=2, bounds=bounds,
#                                              ncrows=args.ncrows, itermax=args.itermax,
#                                              flight_length=args.flight_length, awareness_prob=args.ap,
#                                              hc_interval=args.hc_interval, hc_topk=args.hc_topk,
#                                              hc_steps=args.hc_steps, hc_step_size=args.hc_step_size,
#                                              hc_decay=args.hc_decay, seed=args.seed, verbose=True)
#     elif args.optimizer == "csa":
#         from csa import CSA
#         csa = CSA(fit_fn, dim=2, bounds=bounds, ncrows=args.ncrows, itermax=args.itermax,
#                   flight_length=args.flight_length, awareness_prob=args.ap, seed=args.seed, verbose=True)
#         best, best_fit, history = csa.run()
#     else:
#         # no optimization: default sk-learn SVC defaults
#         best = np.array([0.0, -1.0])  # C=1, gamma=0.1
#         best_fit = fit_fn(best)
#         history = [best_fit]

#     # decode best to actual params
#     C = 10.0 ** best[0]
#     gamma = 10.0 ** best[1]

#     # train final model on full training set
#     clf = train_final(Xtr, ytr, C, gamma)

#     # save results
#     timestamp_s = timestamp()
#     outdir = os.path.join("experiments", "logs", f"run_{timestamp_s}")
#     os.makedirs(outdir, exist_ok=True)
#     save_json({"best_log10": best.tolist(), "best_fit": float(best_fit), "C": float(C), "gamma": float(gamma)}, os.path.join(outdir, "best_params.json"))
#     save_model(clf, os.path.join(outdir, "model.joblib"))
#     # save history
#     save_json({"history": [float(h) for h in history]}, os.path.join(outdir, "history.json"))
#     print("Saved results to", outdir)

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--dataset", default="nslkdd")
#     parser.add_argument("--use_paper_features", type=bool, default=True)
#     parser.add_argument("--optimizer", type=str, default="hc_csa", choices=["hc_csa","csa","none"])
#     parser.add_argument("--ncrows", type=int, default=30)
#     parser.add_argument("--itermax", type=int, default=100)
#     parser.add_argument("--flight_length", type=float, default=1.0)
#     parser.add_argument("--ap", type=float, default=0.1)
#     parser.add_argument("--hc_interval", type=int, default=5)
#     parser.add_argument("--hc_topk", type=int, default=5)
#     parser.add_argument("--hc_steps", type=int, default=10)
#     parser.add_argument("--hc_step_size", type=float, default=0.05)
#     parser.add_argument("--hc_decay", type=float, default=0.95)
#     parser.add_argument("--cv_folds", type=int, default=5)
#     parser.add_argument("--seed", type=int, default=42)
#     args = parser.parse_args()
#     main(args)


## 3rd version

# src/train.py
import argparse
import numpy as np
import os
import joblib
from data_loader import load_nsl_kdd
from preprocess import fit_preprocessors, transform, simple_label_map
from feature_selection import select_features_xgb, select_paper_features
from hc_csa_hybrid import HC_CSA
from svm_wrapper import train_svm, train_final
from utils import save_json, save_model, timestamp
from sklearn.preprocessing import LabelEncoder

from sklearn.preprocessing import LabelEncoder

class SafeLabelEncoder(LabelEncoder):
    """LabelEncoder that can handle unseen labels by mapping them to 'unknown'."""
    def transform_safe(self, y):
        y = np.array(y, dtype=str)
        known = set(self.classes_)
        y_safe = np.array([
            val if val in known else "unknown" for val in y
        ])
        if "unknown" not in self.classes_:
            self.classes_ = np.append(self.classes_, "unknown")
        return super().transform(y_safe)


def prepare_data_nsl(base_dir="data/NSL-KDD", use_paper_features=True):
    train_p = os.path.join(base_dir, "KDDTrain+.txt")
    test_p = os.path.join(base_dir, "KDDTest+.txt")
    tr, te = load_nsl_kdd(train_p, test_p)

    # Ensure label column naming
    if "f41" in tr.columns:
        tr.rename(columns={"f41": "label"}, inplace=True)
    if "f41" in te.columns:
        te.rename(columns={"f41": "label"}, inplace=True)

    tr = tr.loc[:, ~tr.columns.duplicated()]
    te = te.loc[:, ~te.columns.duplicated()]

    # Detect categorical columns
    cat_cols = [c for c in tr.columns if tr[c].dtype == 'object' and c != 'label']
    print(f"[INFO] Categorical columns: {cat_cols}")

    # Fit preprocessors (encoders saved inside)
    encoders, scaler = fit_preprocessors(tr, categorical_cols=cat_cols, save_dir="experiments/preprocessors")

    # Save encoders dict as single artifact for convenience
    joblib.dump(encoders, os.path.join("experiments", "preprocessors", "encoders.joblib"))

    # Transform to numeric arrays
    Xtr_all, ytr, feats = transform(tr, categorical_cols=cat_cols, encoders=encoders, scaler=scaler)
    Xte_all, yte, _ = transform(te, categorical_cols=cat_cols, encoders=encoders, scaler=scaler)

    return Xtr_all, ytr, feats, Xte_all, yte, encoders, scaler


def main(args):
    Xtr_all, ytr, feats, Xte_all, yte, encoders, scaler = prepare_data_nsl(use_paper_features=args.use_paper_features)

    # Encode labels to integers and save label encoder
    le = SafeLabelEncoder()
    ytr_enc = le.fit_transform(ytr)
    # Encode test labels safely
    yte_enc = le.transform_safe(yte)

    joblib.dump(le, "experiments/preprocessors/le_label.joblib")

    # FEATURE SELECTION using XGBoost
    print("[INFO] Running XGBoost feature selection...")
    X_sel, sel_feature_names, sel_idx = select_features_xgb(Xtr_all, ytr_enc, feats, save_dir="experiments/feature_selection", threshold="median")

    # Save selected indices and feature names (used later by Flask)
    os.makedirs("experiments/preprocessors", exist_ok=True)
    joblib.dump(sel_idx, os.path.join("experiments", "preprocessors", "feature_list_indices.joblib"))
    joblib.dump(sel_feature_names, os.path.join("experiments", "preprocessors", "feature_list_names.joblib"))
    print(f"[INFO] Saved selected feature indices ({len(sel_idx)}) and names.")

    # Reduce test set to selected features
    Xte_sel = Xte_all[:, sel_idx]

    # Run HC-CSA optimization (your HC_CSA expects raw C/gamma)
    print("[INFO] Running HC-CSA optimization...")
    hc = HC_CSA(X_sel, ytr_enc,
                ncrows=args.ncrows, itermax=args.itermax,
                flight_length=args.flight_length, awareness_prob=args.ap,
                bounds={"C": (0.1, 100.0), "gamma": (1e-4, 1.0)},
                seed=args.seed,
                hc_interval=args.hc_interval, hc_topk=args.hc_topk,
                hc_steps=args.hc_steps, hc_step_size=args.hc_step_size)
    best, best_fit, history, logfile = hc.run(save_dir="experiments/logs", verbose=True)

    # best contains raw C and gamma (HC_CSA was implemented to use raw)
    C = float(best[0])
    gamma = float(best[1])
    print(f"[RESULT] HC-CSA best C={C:.6f}, gamma={gamma:.6f}, F1={best_fit:.6f}")

    # Train final model on selected features (X_sel is already selected)
    clf, model_path = train_final(X_sel, ytr_enc, C, gamma, save_dir="experiments/final_model")

    # Save run metadata
    outdir = os.path.join("experiments", "runs", f"run_{timestamp()}")
    os.makedirs(outdir, exist_ok=True)
    save_json({
        "model_path": model_path,
        "C": C,
        "gamma": gamma,
        "best_f1": float(best_fit),
        "selected_indices_path": "experiments/preprocessors/feature_list_indices.joblib",
        "selected_feature_names_path": "experiments/preprocessors/feature_list_names.joblib"
    }, os.path.join(outdir, "summary.json"))

    print(f"[INFO] Training complete. Final model → {model_path}")
    print(f"[INFO] Run summary saved → {outdir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--use_paper_features", type=bool, default=True)
    parser.add_argument("--ncrows", type=int, default=20)
    parser.add_argument("--itermax", type=int, default=30)
    parser.add_argument("--flight_length", type=float, default=1.0)
    parser.add_argument("--ap", type=float, default=0.1)
    parser.add_argument("--hc_interval", type=int, default=5)
    parser.add_argument("--hc_topk", type=int, default=3)
    parser.add_argument("--hc_steps", type=int, default=10)
    parser.add_argument("--hc_step_size", type=float, default=0.05)
    parser.add_argument("--hc_decay", type=float, default=0.95)
    parser.add_argument("--cv_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
