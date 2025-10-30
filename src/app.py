# from flask import Flask, render_template, request, jsonify
# import joblib
# import numpy as np
# import pandas as pd
# import os

# # --------------------------------------------------
# # Initialize Flask app
# # --------------------------------------------------
# app = Flask(__name__)

# # --------------------------------------------------
# # Load model and preprocessors
# # --------------------------------------------------
# MODEL_PATH = os.path.join("experiments", "logs", "svm_model_C73.41490762004776_gamma0.7836775363254614.joblib")
# PREPROCESS_DIR = os.path.join("experiments", "preprocessors")

# model = joblib.load(MODEL_PATH)
# scaler = joblib.load(os.path.join(PREPROCESS_DIR, "scaler.joblib"))
# le_label = joblib.load(os.path.join(PREPROCESS_DIR, "le_label.joblib"))

# # Load categorical encoders (protocol_type, service, flag, and label)
# encoders = {}
# for col in ["f1", "f2", "f3", "f41"]:
#     path = os.path.join(PREPROCESS_DIR, f"le_{col}.joblib")
#     encoders[col] = joblib.load(path) if os.path.exists(path) else None

# # Load feature names from scaler (from training phase)
# EXPECTED_FEATURES = None
# if hasattr(scaler, "feature_names_in_"):
#     EXPECTED_FEATURES = list(scaler.feature_names_in_)
# elif hasattr(model, "feature_names_in_"):
#     EXPECTED_FEATURES = list(model.feature_names_in_)

# # --------------------------------------------------
# # Home route
# # --------------------------------------------------
# @app.route('/')
# def home():
#     return render_template('index.html')

# # --------------------------------------------------
# # Prediction route
# # --------------------------------------------------
# @app.route('/predict', methods=['POST'])
# def predict():
#     try:
#         # Read all 41 inputs from form
#         inputs = [request.form.get(f"f{i}") for i in range(1, 42)]
#         df = pd.DataFrame([inputs], columns=[f"f{i}" for i in range(1, 42)])

#         # Encode categorical features
#         for c in ['f1', 'f2', 'f3', 'f41']:
#             if encoders[c] is not None and c in df.columns:
#                 df[c] = encoders[c].transform(df[c])

#         # Convert to numeric type
#         for c in df.columns:
#             try:
#                 df[c] = df[c].astype(float)
#             except ValueError:
#                 df[c] = 0.0

#         # Ensure all expected columns exist
#         if EXPECTED_FEATURES is not None:
#             for col in EXPECTED_FEATURES:
#                 if col not in df.columns:
#                     df[col] = 0.0
#             df = df[EXPECTED_FEATURES]

#         # Scale
#         X_scaled = scaler.transform(df)

#         # Predict
#         pred = model.predict(X_scaled)
#         pred_label = le_label.inverse_transform(pred)[0] if hasattr(le_label, "inverse_transform") else str(pred[0])

#         # Determine result
#         if str(pred_label).lower() == "normal":
#             status, color = "🟢 Normal Traffic", "green"
#         else:
#             status, color = f"🔴 Threat Detected ({pred_label})", "red"

#         return render_template('index.html', prediction=status, color=color)

#     except Exception as e:
#         return render_template('index.html', prediction=f"⚠️ Error: {e}", color="gray")

# # --------------------------------------------------
# # Example input for autofill
# # --------------------------------------------------
# @app.route('/example_input')
# def example_input():
#     example = {f"f{i}": 0 for i in range(1, 42)}
#     example.update({
#         "f1": "tcp",
#         "f2": "http",
#         "f3": "SF",
#         "f41": "normal"
#     })
#     return jsonify(example)

# # --------------------------------------------------
# # Run app
# # --------------------------------------------------
# if __name__ == "__main__":
#     app.run(debug=True)


## 3rd version

# # src/app.py
# from flask import Flask, render_template, request, jsonify
# import joblib
# import pandas as pd
# import numpy as np
# import os
# from src.preprocess import transform  # use same transform function

# app = Flask(__name__)

# # Paths to artifacts created by train.py
# PRE_DIR = os.path.join("experiments", "preprocessors")
# FINAL_MODEL_DIR = os.path.join("experiments", "final_model")

# # load model: choose the latest model saved in final_model dir
# def load_latest_model():
#     if not os.path.exists(FINAL_MODEL_DIR):
#         raise FileNotFoundError(f"No final_model directory found at {FINAL_MODEL_DIR}")
#     files = [f for f in os.listdir(FINAL_MODEL_DIR) if f.endswith(".joblib")]
#     if not files:
#         raise FileNotFoundError("No model files found in experiments/final_model/")
#     files = sorted(files)  # alphabetical sort, typically timestamped
#     return joblib.load(os.path.join(FINAL_MODEL_DIR, files[-1])), os.path.join(FINAL_MODEL_DIR, files[-1])

# model, model_path = load_latest_model()
# print(f"[INFO] Loaded model: {model_path}")

# # Load saved preprocessors
# if os.path.exists(os.path.join(PRE_DIR, "encoders.joblib")):
#     encoders = joblib.load(os.path.join(PRE_DIR, "encoders.joblib"))
# else:
#     # fallback: try loading individual encoders if they exist
#     encoders = {}
#     for c in ["f1", "f2", "f3", "f41"]:
#         p = os.path.join(PRE_DIR, f"le_{c}.joblib")
#         if os.path.exists(p):
#             encoders[c] = joblib.load(p)

# scaler = joblib.load(os.path.join(PRE_DIR, "scaler.joblib"))
# le_label = joblib.load(os.path.join(PRE_DIR, "le_label.joblib"))

# # Load selected feature indices (saved during training)
# feat_idx_path = os.path.join(PRE_DIR, "feature_list_indices.joblib")
# if os.path.exists(feat_idx_path):
#     sel_idx = joblib.load(feat_idx_path)
# else:
#     sel_idx = None
#     print("[WARN] feature_list_indices.joblib not found. The app will attempt to use all features.")


# @app.route("/")
# def home():
#     return render_template("index.html")


# @app.route("/example_input")
# def example_input():
#     # A simple example (normal)
#     example = {f"f{i}": "0" for i in range(1, 42)}
#     example.update({"f1": "tcp", "f2": "http", "f3": "SF", "f4": "181", "f5": "5450", "f41": "normal"})
#     return jsonify(example)


# @app.route("/predict", methods=["POST"])
# def predict():
#     try:
#         # Read inputs
#         inputs = [request.form.get(f"f{i}") for i in range(1, 42)]
#         df = pd.DataFrame([inputs], columns=[f"f{i}" for i in range(1, 42)])

#         # Use same categorical columns as training
#         cat_cols = [c for c in encoders.keys() if c in df.columns]

#         # Use transform() to get preprocessed numeric matrix (this handles encoders + scaler)
#         X_full, y_dummy, feats = transform(df, categorical_cols=cat_cols, encoders=encoders, scaler=scaler)

#         # If selected feature indices exist, reduce accordingly
#         if sel_idx is not None:
#             # X_full is shaped (1, num_features_selected_during_transform) where transform returns [cats + numeric]
#             # Our saved sel_idx refers to indices of the full transformed vector during training (categorical columns included at front).
#             # We must ensure sel_idx fits within X_full columns.
#             X_arr = X_full
#             if X_arr.shape[1] < max(sel_idx) + 1:
#                 # If mismatch, pad zeros to match max index
#                 pad_cols = max(sel_idx) + 1 - X_arr.shape[1]
#                 X_arr = np.hstack([X_arr, np.zeros((X_arr.shape[0], pad_cols))])
#             X_in = X_arr[:, sel_idx]
#         else:
#             X_in = X_full

#         # Predict
#         y_pred = model.predict(X_in)
#         try:
#             label = le_label.inverse_transform(y_pred)[0]
#         except Exception:
#             label = str(y_pred[0])

#         if str(label).lower() == "normal":
#             status, color = "🟢 Normal Traffic", "green"
#         else:
#             status, color = f"🔴 Threat Detected ({label})", "red"

#         return render_template("index.html", prediction=status, color=color)

#     except Exception as e:
#         return render_template("index.html", prediction=f"⚠️ Error: {e}", color="gray")


# if __name__ == "__main__":
#     app.run(debug=True)


## 4th version

# # src/app.py
# from flask import Flask, render_template, request, jsonify
# import joblib
# import pandas as pd
# import numpy as np
# import os
# import pickle
# from preprocess import transform

# # ---------------------------------------------------------
# # Define SafeLabelEncoder (for backward compatibility)
# # ---------------------------------------------------------
# class SafeLabelEncoder:
#     def __init__(self):
#         self.classes_ = []

#     def fit(self, y):
#         from sklearn.preprocessing import LabelEncoder
#         self._le = LabelEncoder().fit(y)
#         self.classes_ = self._le.classes_
#         return self

#     def transform(self, y):
#         return self._le.transform(y)

#     def inverse_transform(self, y):
#         return self._le.inverse_transform(y)


# # ---------------------------------------------------------
# # Flask initialization
# # ---------------------------------------------------------
# app = Flask(__name__)

# PRE_DIR = os.path.join("experiments", "preprocessors")
# FINAL_MODEL_DIR = os.path.join("experiments", "final_model")


# # ---------------------------------------------------------
# # Helper to safely load pickled encoders
# # ---------------------------------------------------------
# def safe_load(path):
#     try:
#         return joblib.load(path)
#     except Exception as e:
#         print(f"[WARN] joblib failed: {e}")
#         with open(path, "rb") as f:
#             try:
#                 return pickle.load(f)
#             except Exception as e2:
#                 raise RuntimeError(f"Failed to load {path}: {e2}")


# # ---------------------------------------------------------
# # Load trained model + preprocessors
# # ---------------------------------------------------------
# def load_latest_model():
#     if not os.path.exists(FINAL_MODEL_DIR):
#         raise FileNotFoundError(f"No final_model directory found at {FINAL_MODEL_DIR}")
#     files = sorted([f for f in os.listdir(FINAL_MODEL_DIR) if f.endswith(".joblib")])
#     if not files:
#         raise FileNotFoundError("No model found in experiments/final_model/")
#     latest = os.path.join(FINAL_MODEL_DIR, files[-1])
#     return joblib.load(latest), latest


# model, model_path = load_latest_model()
# print(f"[INFO] Loaded model: {model_path}")

# scaler = joblib.load(os.path.join(PRE_DIR, "scaler.joblib"))

# # Encoders
# encoders = {}
# for c in ["f1", "f2", "f3"]:
#     p = os.path.join(PRE_DIR, f"le_{c}.joblib")
#     if os.path.exists(p):
#         encoders[c] = joblib.load(p)

# # Label Encoder
# le_label = safe_load(os.path.join(PRE_DIR, "le_label.joblib"))

# # Selected features (if any)
# feat_idx_path = os.path.join(PRE_DIR, "feature_list_indices.joblib")
# sel_idx = joblib.load(feat_idx_path) if os.path.exists(feat_idx_path) else None


# # ---------------------------------------------------------
# # Routes
# # ---------------------------------------------------------
# @app.route("/")
# def home():
#     return render_template("index.html")


# @app.route("/example_input")
# def example_input():
#     example = {f"f{i}": "0" for i in range(1, 41)}  # ✅ exclude f41
#     example.update({"f1": "tcp", "f2": "http", "f3": "SF", "f4": "181", "f5": "5450"})
#     return jsonify(example)


# @app.route("/predict", methods=["POST"])
# def predict():
#     try:
#         # ✅ Collect only features f1–f40
#         inputs = [request.form.get(f"f{i}") for i in range(1, 41)]
#         df = pd.DataFrame([inputs], columns=[f"f{i}" for i in range(1, 41)])

#         # ✅ Ensure no extra columns (like f41)
#         df = df.loc[:, [c for c in df.columns if c != "f41"]]

#         # Categorical columns
#         cat_cols = [c for c in ["f1", "f2", "f3"] if c in df.columns]

#         # Transform input
#         X_full, _, _ = transform(df, categorical_cols=cat_cols, encoders=encoders, scaler=scaler)

#         # Apply feature selection if available
#         if sel_idx is not None:
#             if X_full.shape[1] < max(sel_idx) + 1:
#                 pad = max(sel_idx) + 1 - X_full.shape[1]
#                 X_full = np.hstack([X_full, np.zeros((X_full.shape[0], pad))])
#             X_in = X_full[:, sel_idx]
#         else:
#             X_in = X_full

#         # Predict
#         y_pred = model.predict(X_in)
#         try:
#             label = le_label.inverse_transform(y_pred)[0]
#         except Exception:
#             label = str(y_pred[0])

#         if str(label).lower() == "normal":
#             status, color = "🟢 Normal Traffic", "green"
#         else:
#             status, color = f"🔴 Threat Detected ({label})", "red"

#         return render_template("index.html", prediction=status, color=color)

#     except Exception as e:
#         return render_template("index.html", prediction=f"⚠️ Error: {e}", color="gray")


# # ---------------------------------------------------------
# # Run the app
# # ---------------------------------------------------------
# if __name__ == "__main__":
#     app.run(debug=True)




# # src/app.py
# from flask import Flask, render_template, request, jsonify
# import joblib, pandas as pd, numpy as np, os, pickle
# from preprocess import transform  # local import, no "src." prefix

# app = Flask(__name__)

# # ---------------------------------------------------------------------
# # === Load trained model and preprocessors ===
# # ---------------------------------------------------------------------
# PRE_DIR = os.path.join("experiments", "preprocessors")
# MODEL_DIR = os.path.join("experiments", "final_model")

# def load_latest_model():
#     if not os.path.exists(MODEL_DIR):
#         raise FileNotFoundError(f"No model directory found at {MODEL_DIR}")
#     models = sorted([f for f in os.listdir(MODEL_DIR) if f.endswith(".joblib")])
#     if not models:
#         raise FileNotFoundError("No .joblib model found in final_model/")
#     latest = models[-1]
#     path = os.path.join(MODEL_DIR, latest)
#     model = joblib.load(path)
#     print(f"[INFO] Loaded model → {latest}")
#     return model, path

# model, model_path = load_latest_model()

# # Load encoders + scaler
# enc_path = os.path.join(PRE_DIR, "encoders.joblib")
# scaler_path = os.path.join(PRE_DIR, "scaler.joblib")
# label_path = os.path.join(PRE_DIR, "le_label.joblib")

# encoders = joblib.load(enc_path) if os.path.exists(enc_path) else {}
# scaler = joblib.load(scaler_path)

# from sklearn.preprocessing import LabelEncoder
# class SafeLabelEncoder(LabelEncoder):
#     pass

# # Robust SafeLabelEncoder loader
# def safe_load(path):
#     try:
#         return joblib.load(path)
#     except Exception as e:
#         print(f"[WARN] joblib failed: {e}")
#         try:
#             with open(path, "rb") as f:
#                 return pickle.load(f)
#         except Exception as e2:
#             raise RuntimeError(f"Failed to load {path}: {e2}")

# le_label = safe_load(label_path)

# # Feature selection indices (optional)
# sel_idx_path = os.path.join(PRE_DIR, "feature_list_indices.joblib")
# sel_idx = joblib.load(sel_idx_path) if os.path.exists(sel_idx_path) else None

# # ---------------------------------------------------------------------
# # === Routes ===
# # ---------------------------------------------------------------------
# @app.route("/")
# def home():
#     return render_template("index.html")

# @app.route("/example_input")
# def example_input():
#     """Return pre-filled example input for the web form."""
#     # Default to a known threat (e.g., smurf)
#     example = {
#         "f1": "icmp",    # protocol_type
#         "f2": "ecr_i",   # service
#         "f3": "SF",      # flag
#         "f4": "1032",    # src_bytes
#         "f5": "0",       # dst_bytes
#         "f6": "0", "f7": "0", "f8": "0", "f9": "0", "f10": "0",
#         "f11": "0", "f12": "0", "f13": "0", "f14": "0", "f15": "0",
#         "f16": "0", "f17": "0", "f18": "0", "f19": "0", "f20": "0",
#         "f21": "0", "f22": "0", "f23": "0", "f24": "0", "f25": "0",
#         "f26": "0", "f27": "0", "f28": "0", "f29": "0", "f30": "0",
#         "f31": "0", "f32": "0", "f33": "0", "f34": "0", "f35": "0",
#         "f36": "0", "f37": "0", "f38": "0", "f39": "0", "f40": "0", "f41": "smurf"
#     }
#     return jsonify(example)


# @app.route("/predict", methods=["POST"])
# def predict():
#     try:
#         # Get all features except f41 (label)
#         feature_cols = [f"f{i}" for i in range(1, 42) if i != 41]
#         inputs = [request.form.get(c) for c in feature_cols]
#         df = pd.DataFrame([inputs], columns=feature_cols)

#         cat_cols = ["f1", "f2", "f3"]
#         num_cols = [c for c in df.columns if c not in cat_cols]
#         df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0)

#         # Apply full transform (same as training)
#         X_full, _, _ = transform(df, categorical_cols=cat_cols, encoders=encoders, scaler=scaler)

#         # Apply feature selection
#         if sel_idx is not None:
#             if X_full.shape[1] <= max(sel_idx):
#                 pad = max(sel_idx) + 1 - X_full.shape[1]
#                 X_full = np.hstack([X_full, np.zeros((X_full.shape[0], pad))])
#             X_in = X_full[:, sel_idx]
#         else:
#             X_in = X_full

#         print("[DEBUG] Raw input DF:\n", df.head())
#         print("[DEBUG] Encoded + scaled features shape:", X_in.shape)
#         print("[DEBUG] Encoded + scaled values:\n", X_in)

#         # Predict
#         y_pred = model.predict(X_in)
#         try:
#             label = le_label.inverse_transform(y_pred)[0]
#         except Exception:
#             label = str(y_pred[0])
#         print(f"[PREDICT] Raw label → {label}")

#         # Map result for UI
#         if str(label).lower() == "normal":
#             status, color = "🟢 Normal Traffic", "green"
#         else:
#             status, color = f"🔴 Threat Detected ({label})", "red"

#         return render_template("index.html", prediction=status, color=color)
#     except Exception as e:
#         print(f"[ERROR] {e}")
#         return render_template("index.html", prediction=f"⚠️ Error: {e}", color="gray")

# if __name__ == "__main__":
#     app.run(debug=True)

# src/app.py
from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os
import pickle
from sklearn.preprocessing import LabelEncoder
from preprocess import transform  # your existing preprocess function

# ====== Define SafeLabelEncoder (fix joblib loading issue) ======
class SafeLabelEncoder(LabelEncoder):
    """Compatible LabelEncoder for unpickling."""
    pass

app = Flask(__name__)

# ====== Paths ======
PRE_DIR = os.path.join("experiments", "preprocessors")
FINAL_MODEL_DIR = os.path.join("experiments", "final_model")

# ====== Safe load for joblib/pickle ======
def safe_load(path):
    """Safely load pickle files, handling SafeLabelEncoder issues."""
    try:
        return joblib.load(path)
    except Exception as e1:
        print(f"[WARN] joblib failed: {e1}")
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception as e2:
            raise RuntimeError(f"Failed to load {path}: {e2}")

# ====== Load model ======
def load_latest_model():
    if not os.path.exists(FINAL_MODEL_DIR):
        raise FileNotFoundError(f"No final_model directory found at {FINAL_MODEL_DIR}")
    files = sorted([f for f in os.listdir(FINAL_MODEL_DIR) if f.endswith(".joblib")])
    if not files:
        raise FileNotFoundError("No model found in experiments/final_model/")
    model_path = os.path.join(FINAL_MODEL_DIR, files[-1])
    model = joblib.load(model_path)
    print(f"[INFO] Loaded model → {os.path.basename(model_path)}")
    return model, model_path

model, model_path = load_latest_model()

# ====== Load preprocessors ======
encoders = joblib.load(os.path.join(PRE_DIR, "encoders.joblib"))
scaler = joblib.load(os.path.join(PRE_DIR, "scaler.joblib"))
le_label = safe_load(os.path.join(PRE_DIR, "le_label.joblib"))

feat_idx_path = os.path.join(PRE_DIR, "feature_list_indices.joblib")
sel_idx = joblib.load(feat_idx_path) if os.path.exists(feat_idx_path) else None

print(f"[INFO] Loaded encoders for {list(encoders.keys())}")
if sel_idx is not None:
    print(f"[INFO] Loaded {len(sel_idx)} selected feature indices.")
else:
    print("[WARN] No feature_list_indices.joblib found; using all features.")

# ====== Flask routes ======
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/example_input")
def example_input():
    """Return example for both normal and attack cases."""
    t = request.args.get("type", "normal")
    example = {f"f{i}": "0" for i in range(1, 42)}

    if t.lower() == "attack":
        # smurf attack example
        example.update({
            "f1": "icmp", "f2": "ecr_i", "f3": "SF",
            "f4": "0", "f5": "0"
        })
    else:
        # normal example
        example.update({
            "f1": "tcp", "f2": "http", "f3": "SF",
            "f4": "181", "f5": "5450"
        })

    # we still send f41 for UI completeness, but drop before prediction
    example["f41"] = t.lower()
    return jsonify(example)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get all inputs from the form
        inputs = {f"f{i}": request.form.get(f"f{i}", "0") for i in range(1, 42)}
        df = pd.DataFrame([inputs])

        # ✅ Drop f41 before transforming (since it’s the label)
        if "f41" in df.columns:
            df = df.drop(columns=["f41"])

        cat_cols = [c for c in encoders.keys() if c in df.columns]
        print("[DEBUG] Input DF columns:", df.columns.tolist())

        # Transform using saved encoders + scaler
        X_full, _, feats = transform(df, categorical_cols=cat_cols, encoders=encoders, scaler=scaler)

        # Align feature selection indices
        if sel_idx is not None:
            if X_full.shape[1] <= max(sel_idx):
                pad = max(sel_idx) + 1 - X_full.shape[1]
                X_full = np.hstack([X_full, np.zeros((X_full.shape[0], pad))])
            X_in = X_full[:, sel_idx]
        else:
            X_in = X_full

        # Predict
        y_pred = model.predict(X_in)
        try:
            label = le_label.inverse_transform(y_pred)[0]
        except Exception:
            label = str(y_pred[0])

        print("[PREDICT] Predicted label:", label)

        if label.lower() == "normal":
            status, color = "🟢 Normal Traffic", "green"
        else:
            status, color = f"🔴 Threat Detected ({label})", "red"

        return render_template("index.html", prediction=status, color=color)

    except Exception as e:
        print("[ERROR]", e)
        return render_template("index.html", prediction=f"⚠️ Error: {e}", color="gray")

if __name__ == "__main__":
    app.run(debug=True)
