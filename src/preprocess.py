# # src/preprocess.py
# import pandas as pd
# import numpy as np
# from sklearn.preprocessing import LabelEncoder, MinMaxScaler
# import joblib
# import os

# def fit_preprocessors(df, categorical_cols, save_dir="experiments/preprocessors"):
#     os.makedirs(save_dir, exist_ok=True)
#     encoders = {}
#     for col in categorical_cols:
#         le = LabelEncoder()
#         df[col] = df[col].astype(str)
#         le.fit(df[col])
#         encoders[col] = le
#         joblib.dump(le, os.path.join(save_dir, f"le_{col}.joblib"))
#     scaler = MinMaxScaler()
#     scaler.fit(df.drop(columns=categorical_cols + ['label'], errors='ignore'))
#     joblib.dump(scaler, os.path.join(save_dir, "scaler.joblib"))
#     return encoders, scaler

# def transform(df, categorical_cols, encoders, scaler):
#     df = df.copy()
#     for col in categorical_cols:
#         df[col] = df[col].astype(str)
#         le = encoders[col]
#         df[col] = le.transform(df[col])
#     features = [c for c in df.columns if c != 'label']
#     X = df[features].values
#     X = scaler.transform(X)
#     y = df['label'].values
#     return X, y, features

# def simple_label_map(y_series):
#     # Convert attack labels into numeric classes
#     # This is a simple mapping: keep unique labels and map them to ints.
#     unique = sorted(y_series.unique())
#     mapping = {lab: idx for idx, lab in enumerate(unique)}
#     return mapping

# if __name__ == "__main__":
#     print("preprocess module - used by train.py")


# # src/preprocess.py
# import pandas as pd
# import numpy as np
# import os
# import joblib
# from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# def fit_preprocessors(df, categorical_cols, save_dir="experiments/preprocessors"):
#     """
#     Fit LabelEncoders for categorical columns and a MinMaxScaler for numeric features.
#     Saves them in experiments/preprocessors for later reuse.
#     """
#     os.makedirs(save_dir, exist_ok=True)
#     encoders = {}
#     df = df.copy()

#     # 1️⃣ Encode each categorical column
#     for col in categorical_cols:
#         le = LabelEncoder()
#         df[col] = df[col].astype(str)
#         le.fit(df[col])
#         encoders[col] = le
#         joblib.dump(le, os.path.join(save_dir, f"le_{col}.joblib"))

#     # 2️⃣ Scale numeric columns (exclude label + categorical ones)
#     numeric_cols = [c for c in df.columns if c not in categorical_cols + ["label"]]
#     scaler = MinMaxScaler()
#     scaler.fit(df[numeric_cols])
#     joblib.dump(scaler, os.path.join(save_dir, "scaler.joblib"))

#     return encoders, scaler


# def transform(df, categorical_cols, encoders, scaler):
#     """
#     Apply saved LabelEncoders and MinMaxScaler to transform a dataframe into numeric arrays.
#     Returns: X, y, feature_names
#     """
#     df = df.copy()
#     for col in categorical_cols:
#         df[col] = df[col].astype(str)
#         df[col] = encoders[col].transform(df[col])

#     numeric_cols = [c for c in df.columns if c not in categorical_cols + ["label"]]
#     X_num = scaler.transform(df[numeric_cols])
#     X_cat = df[categorical_cols].to_numpy() if categorical_cols else np.empty((len(df), 0))
#     X = np.concatenate([X_cat, X_num], axis=1)
#     y = df["label"].values
#     feature_names = categorical_cols + numeric_cols
#     return X, y, feature_names


# def simple_label_map(y_series):
#     """Map unique attack labels → integer IDs (for SVM)."""
#     unique = sorted(y_series.unique())
#     mapping = {lab: idx for idx, lab in enumerate(unique)}
#     return mapping


# if __name__ == "__main__":
#     print("preprocess module - used by train.py")


# # # ---------- Quick manual test ----------
# # if __name__ == "__main__":
# #     from data_loader import load_nsl_kdd
# #     base = os.path.join("data", "NSL-KDD")
# #     tr, te = load_nsl_kdd(os.path.join(base, "KDDTrain+.txt"), os.path.join(base, "KDDTest+.txt"))

# #     # Detect categorical columns automatically
# #     cat_cols = [c for c in tr.columns if tr[c].dtype == "object" and c != "label"]
# #     print("Categorical columns detected:", cat_cols)

# #     encoders, scaler = fit_preprocessors(tr, categorical_cols=cat_cols)
# #     X, y, feats = transform(tr, categorical_cols=cat_cols, encoders=encoders, scaler=scaler)
# #     print("Transformed shape:", X.shape, "Labels:", len(np.unique(y)))



## 3rd version


# src/preprocess.py
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

def fit_preprocessors(df, categorical_cols, save_dir="experiments/preprocessors"):
    """
    Fit LabelEncoders for categorical columns and a MinMaxScaler for numeric features.
    Saves them in experiments/preprocessors for later reuse.
    """
    os.makedirs(save_dir, exist_ok=True)
    encoders = {}
    df = df.copy()

    # Fit LabelEncoders
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = df[col].astype(str)
        le.fit(df[col])
        encoders[col] = le
        joblib.dump(le, os.path.join(save_dir, f"le_{col}.joblib"))

    # Scale numeric columns (exclude label + categorical ones)
    numeric_cols = [c for c in df.columns if c not in categorical_cols + ["label"]]
    scaler = MinMaxScaler()
    # pass a DataFrame to preserve feature names (scaler.feature_names_in_)
    scaler.fit(df[numeric_cols])
    joblib.dump(scaler, os.path.join(save_dir, "scaler.joblib"))

    return encoders, scaler


def transform(df, categorical_cols, encoders, scaler):
    """
    Apply saved LabelEncoders and MinMaxScaler to transform a dataframe into numeric arrays.
    Handles unseen labels gracefully by assigning them to -1 or a default value.
    """
    df = df.copy()
    y = df["label"].values if "label" in df.columns else np.array([""] * len(df))

    # --- Handle categorical columns safely ---
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].astype(str)
            if col in encoders and encoders[col] is not None:
                le = encoders[col]
                # map unseen values to a default
                df[col] = df[col].apply(lambda x: x if x in le.classes_ else "unknown")

                # extend encoder with "unknown" if needed
                if "unknown" not in le.classes_:
                    le.classes_ = np.append(le.classes_, "unknown")

                df[col] = le.transform(df[col])
            else:
                # fallback local encoder if not found
                le_tmp = LabelEncoder()
                df[col] = le_tmp.fit_transform(df[col])

    # --- Numeric scaling ---
    numeric_cols = [c for c in df.columns if c not in categorical_cols + ["label"]]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    X_num = scaler.transform(df[numeric_cols])
    X_cat = df[categorical_cols].to_numpy() if categorical_cols else np.empty((len(df), 0))
    X = np.concatenate([X_cat, X_num], axis=1)

    feature_names = list(categorical_cols) + list(numeric_cols)
    return X, y, feature_names



def simple_label_map(y_series):
    """Map unique attack labels → integer IDs (for SVM)."""
    unique = sorted(y_series.unique())
    mapping = {lab: idx for idx, lab in enumerate(unique)}
    return mapping


if __name__ == "__main__":
    print("preprocess module loaded")
