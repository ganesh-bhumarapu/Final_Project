# # # src/feature_selection.py
# # import numpy as np

# # # Paper-provided indices (1-based in the paper). We'll convert to 0-based.
# # NSL_PAPER_IDX_1BASED = [2,3,4,5,6,8,14,23,26,29,30,35,36,37,38]
# # UNR_PAPER_IDX_1BASED = [4,10,14,19,23,26,28]

# # def to_zero_based(lst):
# #     return [i-1 for i in lst]

# # NSL_IDX = to_zero_based(NSL_PAPER_IDX_1BASED)
# # UNR_IDX = to_zero_based(UNR_PAPER_IDX_1BASED)

# # def select_paper_features(X, dataset="nsl"):
# #     if dataset.lower() == "nsl" or dataset.lower()=="nsl-kdd" or dataset.lower()=="nslkdd":
# #         idx = NSL_IDX
# #     else:
# #         idx = UNR_IDX
# #     return X[:, idx], idx

# # # If you later want to recompute XGBoost importances, add code here (not now).



# # src/feature_selection.py
# import os
# import joblib
# import numpy as np
# import pandas as pd
# from xgboost import XGBClassifier
# from sklearn.feature_selection import SelectFromModel


# def select_features_xgb(X, y, feature_names, save_dir="experiments/feature_selection", threshold="median"):
#     """
#     Train XGBoost model to get feature importances and select top ones.
#     threshold: float or "median" (selects features above median importance)
#     """
#     os.makedirs(save_dir, exist_ok=True)

#     print("[INFO] Training XGBoost for feature selection...")
#     model = XGBClassifier(
#         n_estimators=100,
#         max_depth=6,
#         learning_rate=0.1,
#         subsample=0.8,
#         colsample_bytree=0.8,
#         random_state=42,
#         n_jobs=-1,
#         use_label_encoder=False,
#         eval_metric="logloss",
#     )
#     model.fit(X, y)

#     importances = model.feature_importances_
#     print("[INFO] XGBoost training complete.")
#     print("[INFO] Top 10 important features:")
#     top_indices = np.argsort(importances)[::-1][:10]
#     for i in top_indices:
#         print(f"{feature_names[i]}: {importances[i]:.4f}")

#     # Select features above the threshold
#     selector = SelectFromModel(model, threshold=threshold, prefit=True)
#     X_selected = selector.transform(X)
#     selected_idx = selector.get_support(indices=True)
#     selected_features = [feature_names[i] for i in selected_idx]

#     # Save for later use
#     joblib.dump(selected_idx, os.path.join(save_dir, "selected_indices.joblib"))
#     joblib.dump(selected_features, os.path.join(save_dir, "selected_feature_names.joblib"))

#     print(f"[INFO] Selected {len(selected_features)} features out of {len(feature_names)}.")
#     return X_selected, selected_features


# # ---------- Quick manual test ----------
# if __name__ == "__main__":
#     import numpy as np
#     from data_loader import load_nsl_kdd
#     from preprocess import fit_preprocessors, transform
#     from sklearn.preprocessing import LabelEncoder

#     base = os.path.join("data", "NSL-KDD")
#     tr, te = load_nsl_kdd(os.path.join(base, "KDDTrain+.txt"), os.path.join(base, "KDDTest+.txt"))

#     # Ensure only one label column
#     # Keep only 'label' and drop 'f41' if both exist
#     if 'f41' in tr.columns:
#         tr.rename(columns={'f41': 'label'}, inplace=True)
#     if 'f41' in te.columns:
#         te.rename(columns={'f41': 'label'}, inplace=True)

#     # Remove any duplicate columns
#     tr = tr.loc[:, ~tr.columns.duplicated()]
#     te = te.loc[:, ~te.columns.duplicated()]

#     # Define categorical columns
#     cat_cols = ['f1', 'f2', 'f3']

#     # Fit preprocessors and transform
#     encoders, scaler = fit_preprocessors(tr, categorical_cols=cat_cols)
#     X, y, feats = transform(tr, categorical_cols=cat_cols, encoders=encoders, scaler=scaler)

#     # Ensure y is 1D
#     if isinstance(y, pd.DataFrame):
#         y = y.squeeze()  # convert dataframe column to 1D array

#     # Convert string labels to integers
#     le_label = LabelEncoder()
#     y_enc = le_label.fit_transform(y)

#     # Save the label encoder for reuse
#     os.makedirs("experiments/preprocessors", exist_ok=True)
#     joblib.dump(le_label, os.path.join("experiments/preprocessors", "le_label.joblib"))

#     # Perform feature selection
#     X_sel, feats_sel = select_features_xgb(X, y_enc, feats)
#     print("Selected features:", feats_sel)


## 3rd version

# src/feature_selection.py
import os
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.feature_selection import SelectFromModel


def select_features_xgb(X, y, feature_names, save_dir="experiments/feature_selection", threshold="median"):
    """
    Train XGBoost model to get feature importances and select top ones.
    Returns: X_selected (numpy), selected_feature_names (list), selected_indices (np.array)
    """
    os.makedirs(save_dir, exist_ok=True)

    print("[INFO] Training XGBoost for feature selection...")
    model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        use_label_encoder=False,
        eval_metric="logloss",
    )
    model.fit(X, y)

    importances = model.feature_importances_
    print("[INFO] XGBoost training complete.")
    print("[INFO] Top 10 important features:")
    top_indices = np.argsort(importances)[::-1][:10]
    for i in top_indices:
        print(f"{feature_names[i]}: {importances[i]:.4f}")

    # Select features above the threshold
    selector = SelectFromModel(model, threshold=threshold, prefit=True)
    X_selected = selector.transform(X)
    selected_idx = selector.get_support(indices=True)
    selected_features = [feature_names[i] for i in selected_idx]

    # Save for later use
    joblib.dump(selected_idx, os.path.join(save_dir, "selected_indices.joblib"))
    joblib.dump(selected_features, os.path.join(save_dir, "selected_feature_names.joblib"))
    joblib.dump(importances, os.path.join(save_dir, "feature_importances.joblib"))

    print(f"[INFO] Selected {len(selected_features)} features out of {len(feature_names)}.")
    return X_selected, selected_features, selected_idx


def select_paper_features(X, dataset="nsl"):
    """
    Compatibility wrapper: try to load previously saved selected indices.
    If not found, return X unchanged + full indices.
    """
    sel_path = os.path.join("experiments", "feature_selection", "selected_indices.joblib")
    if os.path.exists(sel_path):
        idx = joblib.load(sel_path)
        print(f"[INFO] Loaded {len(idx)} selected feature indices from {sel_path}")
        return X[:, idx], idx
    else:
        print("[WARN] No saved selected_indices.joblib found — returning all features.")
        idx = np.arange(X.shape[1])
        return X, idx


# ---------- Quick manual test ----------
if __name__ == "__main__":
    import numpy as np
    from data_loader import load_nsl_kdd
    from preprocess import fit_preprocessors, transform
    from sklearn.preprocessing import LabelEncoder

    base = os.path.join("data", "NSL-KDD")
    tr, te = load_nsl_kdd(os.path.join(base, "KDDTrain+.txt"), os.path.join(base, "KDDTest+.txt"))

    # Ensure label is named 'label'
    if 'f41' in tr.columns:
        tr.rename(columns={'f41': 'label'}, inplace=True)
    if 'f41' in te.columns:
        te.rename(columns={'f41': 'label'}, inplace=True)

    tr = tr.loc[:, ~tr.columns.duplicated()]

    cat_cols = ['f1', 'f2', 'f3']
    encoders, scaler = fit_preprocessors(tr, categorical_cols=cat_cols)
    X, y, feats = transform(tr, categorical_cols=cat_cols, encoders=encoders, scaler=scaler)

    if isinstance(y, pd.DataFrame):
        y = y.squeeze()

    le_label = LabelEncoder()
    y_enc = le_label.fit_transform(y)
    os.makedirs("experiments/preprocessors", exist_ok=True)
    joblib.dump(le_label, os.path.join("experiments/preprocessors", "le_label.joblib"))

    X_sel, feats_sel, idx = select_features_xgb(X, y_enc, feats)
    print("Selected features:", feats_sel)
