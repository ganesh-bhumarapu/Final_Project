# # src/hc_csa_hybrid.py
# import os
# import numpy as np
# import random
# from tqdm import trange
# from hill_climbing import HillClimbingOptimizer
# from svm_wrapper import train_svm
# import joblib

# class HC_CSA:
#     """
#     Hybrid Hill-Climbing enhanced Crow Search Algorithm (HC-CSA).
#     - Each crow represents [C, gamma] in linear space (you can change to log-space if desired).
#     - Every `hc_interval` iterations we pick top `hc_topk` memories and run local hill climbing.
#     """

#     def __init__(self, X, y,
#                  ncrows=20, itermax=50, flight_length=1.0, awareness_prob=0.1,
#                  bounds=None, seed=42,
#                  hc_interval=5, hc_topk=3, hc_steps=10, hc_step_size=0.1):
#         self.X = X
#         self.y = y
#         self.ncrows = ncrows
#         self.itermax = itermax
#         self.fl = flight_length
#         self.ap = awareness_prob
#         self.seed = seed
#         self.hc_interval = hc_interval
#         self.hc_topk = hc_topk
#         self.hc_steps = hc_steps
#         self.hc_step_size = hc_step_size

#         self.bounds = bounds if bounds is not None else {"C": (0.1, 100.0), "gamma": (1e-4, 1.0)}
#         np.random.seed(seed)
#         random.seed(seed)

#     def _initialize(self):
#         low = np.array([self.bounds["C"][0], self.bounds["gamma"][0]])
#         high = np.array([self.bounds["C"][1], self.bounds["gamma"][1]])
#         pos = np.random.uniform(low, high, size=(self.ncrows, 2))
#         memory = pos.copy()
#         memory_fitness = np.array([self._fitness(p) for p in memory])
#         return pos, memory, memory_fitness

#     def _clip(self, x):
#         x[0] = np.clip(x[0], self.bounds["C"][0], self.bounds["C"][1])
#         x[1] = np.clip(x[1], self.bounds["gamma"][0], self.bounds["gamma"][1])
#         return x

#     def _fitness(self, x):
#         """x is array-like [C, gamma]"""
#         C = float(x[0])
#         gamma = float(x[1])
#         # Using the train_svm wrapper which returns a dict with "f1"
#         res = train_svm(self.X, self.y, C=C, gamma=gamma, test_size=0.2)
#         return float(res["f1"])

#     def _run_hc_on_topk(self, memory, memory_fitness):
#         """Run Hill Climbing on top-k memories and replace if improved."""
#         # indices sorted descending by fitness
#         idx_sorted = np.argsort(memory_fitness)[::-1]
#         topk = idx_sorted[:self.hc_topk]
#         for idx in topk:
#             init = memory[idx].copy()
#             hc = HillClimbingOptimizer(self.X, self.y, init_params=init,
#                                        bounds=self.bounds, step_size=self.hc_step_size,
#                                        max_iter=self.hc_steps)
#             new_pos, new_fit = hc.optimize()
#             # If hill climbing improved the solution, update memory
#             if new_fit > memory_fitness[idx]:
#                 memory[idx] = new_pos
#                 memory_fitness[idx] = new_fit
#         return memory, memory_fitness

#     def run(self, save_dir="experiments/logs", verbose=True):
#         os.makedirs(save_dir, exist_ok=True)
#         pos, memory, memory_fitness = self._initialize()
#         best_idx = np.argmax(memory_fitness)
#         best = memory[best_idx].copy()
#         best_fit = memory_fitness[best_idx]
#         history = [best_fit]

#         if verbose:
#             print(f"[HC-CSA] Initialized. Best initial F1 = {best_fit:.4f}")

#         for t in trange(self.itermax, desc="HC-CSA iter", disable=not verbose):
#             # one CSA iteration
#             for i in range(self.ncrows):
#                 j = np.random.randint(0, self.ncrows)
#                 while j == i:
#                     j = np.random.randint(0, self.ncrows)
#                 r = np.random.rand()
#                 if r >= self.ap:
#                     rand = np.random.rand(2)
#                     new_pos = pos[i] + self.fl * rand * (memory[j] - pos[i])
#                 else:
#                     low = np.array([self.bounds["C"][0], self.bounds["gamma"][0]])
#                     high = np.array([self.bounds["C"][1], self.bounds["gamma"][1]])
#                     new_pos = np.random.uniform(low, high, size=2)
#                 new_pos = self._clip(new_pos)
#                 new_fit = self._fitness(new_pos)
#                 if new_fit > memory_fitness[i]:
#                     memory[i] = new_pos
#                     memory_fitness[i] = new_fit
#                 pos[i] = new_pos

#             # optional HC refinement every hc_interval iterations
#             if (t + 1) % self.hc_interval == 0:
#                 if verbose:
#                     print(f"[HC-CSA] Running Hill Climbing on top-{self.hc_topk} memories at iter {t+1}")
#                 memory, memory_fitness = self._run_hc_on_topk(memory, memory_fitness)

#             # update global best
#             best_idx = np.argmax(memory_fitness)
#             if memory_fitness[best_idx] > best_fit:
#                 best_fit = memory_fitness[best_idx]
#                 best = memory[best_idx].copy()
#             history.append(best_fit)
#             if verbose:
#                 print(f"[HC-CSA] Iter {t+1}/{self.itermax} → Best F1 = {best_fit:.4f}")

#         # save best found
#         out = {
#             "best_log": {"C": float(best[0]), "gamma": float(best[1])},
#             "best_f1": float(best_fit),
#             "history": [float(h) for h in history]
#         }
#         fname = os.path.join(save_dir, f"hc_csa_run_{np.random.randint(10**6)}.joblib")
#         joblib.dump(out, fname)
#         if verbose:
#             print(f"[HC-CSA] Finished. Best params: C={best[0]:.6f}, gamma={best[1]:.6f}, F1={best_fit:.6f}")
#             print(f"[HC-CSA] Results saved to {fname}")
#         return best, best_fit, history, fname


# # -------------------------
# # Quick test (standalone)
# # -------------------------
# if __name__ == "__main__":
#     import os
#     import pandas as pd
#     from data_loader import load_nsl_kdd
#     from preprocess import fit_preprocessors, transform
#     from sklearn.preprocessing import LabelEncoder

#     base = os.path.join("data", "NSL-KDD")
#     tr, te = load_nsl_kdd(os.path.join(base, "KDDTrain+.txt"), os.path.join(base, "KDDTest+.txt"))

#     # ensure label column
#     if "f41" in tr.columns:
#         tr.rename(columns={"f41": "label"}, inplace=True)
#     tr = tr.loc[:, ~tr.columns.duplicated()]

#     # prepare data and labels
#     cat_cols = ["f1", "f2", "f3"]
#     encoders, scaler = fit_preprocessors(tr, categorical_cols=cat_cols)
#     X_all, y_all, feats = transform(tr, categorical_cols=cat_cols, encoders=encoders, scaler=scaler)

#     # flatten y if needed
#     if isinstance(y_all, pd.DataFrame):
#         y_all = y_all.iloc[:, 0]
#     if isinstance(y_all, np.ndarray) and y_all.ndim > 1:
#         y_all = y_all[:, 0]

#     # encode labels numeric
#     le = LabelEncoder()
#     y_enc = le.fit_transform(y_all)
#     os.makedirs("experiments/preprocessors", exist_ok=True)
#     joblib.dump(le, "experiments/preprocessors/le_label.joblib")

#     # For fast test use a subset (change to full data for final experiments)
#     X = X_all[:5000]
#     y = y_enc[:5000]

#     # HC-CSA parameters (small for quick test)
#     hc_csa = HC_CSA(X, y,
#                     ncrows=6,
#                     itermax=6,
#                     flight_length=1.0,
#                     awareness_prob=0.1,
#                     bounds={"C": (0.1, 100.0), "gamma": (1e-4, 1.0)},
#                     seed=42,
#                     hc_interval=2,
#                     hc_topk=2,
#                     hc_steps=5,
#                     hc_step_size=0.2)

#     best, best_fit, history, saved = hc_csa.run(save_dir="experiments/logs", verbose=True)
#     print("Best:", best, "F1:", best_fit)



## 3rd version


# src/hc_csa_hybrid.py
import os
import numpy as np
import random
from tqdm import trange
from hill_climbing import HillClimbingOptimizer
from svm_wrapper import train_svm
import joblib

class HC_CSA:
    """
    Hybrid Crow Search Algorithm with intermittent Hill Climbing refinements.
    Works on raw (C, gamma) parameter space.
    """

    def __init__(self, X, y,
                 ncrows=20, itermax=50, flight_length=1.0, awareness_prob=0.1,
                 bounds=None, seed=42,
                 hc_interval=5, hc_topk=3, hc_steps=10, hc_step_size=0.1):
        self.X = X
        self.y = y
        self.ncrows = ncrows
        self.itermax = itermax
        self.fl = flight_length
        self.ap = awareness_prob
        self.seed = seed
        self.hc_interval = hc_interval
        self.hc_topk = hc_topk
        self.hc_steps = hc_steps
        self.hc_step_size = hc_step_size

        self.bounds = bounds if bounds is not None else {"C": (0.1, 100.0), "gamma": (1e-4, 1.0)}
        np.random.seed(seed)
        random.seed(seed)

    def _initialize(self):
        low = np.array([self.bounds["C"][0], self.bounds["gamma"][0]])
        high = np.array([self.bounds["C"][1], self.bounds["gamma"][1]])
        pos = np.random.uniform(low, high, size=(self.ncrows, 2))
        memory = pos.copy()
        memory_fitness = np.array([self._fitness(p) for p in memory])
        return pos, memory, memory_fitness

    def _clip(self, x):
        x[0] = np.clip(x[0], self.bounds["C"][0], self.bounds["C"][1])
        x[1] = np.clip(x[1], self.bounds["gamma"][0], self.bounds["gamma"][1])
        return x

    def _fitness(self, x):
        """x is array-like [C, gamma]"""
        C = float(x[0])
        gamma = float(x[1])
        res = train_svm(self.X, self.y, C=C, gamma=gamma, test_size=0.2)
        return float(res["f1"])

    def _run_hc_on_topk(self, memory, memory_fitness):
        idx_sorted = np.argsort(memory_fitness)[::-1]
        topk = idx_sorted[:self.hc_topk]
        for idx in topk:
            init = memory[idx].copy()
            hc = HillClimbingOptimizer(self.X, self.y, init_params=init,
                                       bounds=self.bounds, step_size=self.hc_step_size,
                                       max_iter=self.hc_steps)
            new_pos, new_fit = hc.optimize()
            if new_fit > memory_fitness[idx]:
                memory[idx] = new_pos
                memory_fitness[idx] = new_fit
        return memory, memory_fitness

    def run(self, save_dir="experiments/logs", verbose=True):
        os.makedirs(save_dir, exist_ok=True)
        pos, memory, memory_fitness = self._initialize()
        best_idx = np.argmax(memory_fitness)
        best = memory[best_idx].copy()
        best_fit = memory_fitness[best_idx]
        history = [best_fit]

        if verbose:
            print(f"[HC-CSA] Initialized. Best initial F1 = {best_fit:.4f}")

        for t in trange(self.itermax, desc="HC-CSA iter", disable=not verbose):
            # CSA update
            for i in range(self.ncrows):
                j = np.random.randint(0, self.ncrows)
                while j == i:
                    j = np.random.randint(0, self.ncrows)
                r = np.random.rand()
                if r >= self.ap:
                    rand = np.random.rand(2)
                    new_pos = pos[i] + self.fl * rand * (memory[j] - pos[i])
                else:
                    low = np.array([self.bounds["C"][0], self.bounds["gamma"][0]])
                    high = np.array([self.bounds["C"][1], self.bounds["gamma"][1]])
                    new_pos = np.random.uniform(low, high, size=2)
                new_pos = self._clip(new_pos)
                new_fit = self._fitness(new_pos)
                if new_fit > memory_fitness[i]:
                    memory[i] = new_pos
                    memory_fitness[i] = new_fit
                pos[i] = new_pos

            # Hill Climbing refinement
            if (t + 1) % self.hc_interval == 0:
                if verbose:
                    print(f"[HC-CSA] Running Hill Climbing on top-{self.hc_topk} memories at iter {t+1}")
                memory, memory_fitness = self._run_hc_on_topk(memory, memory_fitness)

            # update global best
            best_idx = np.argmax(memory_fitness)
            if memory_fitness[best_idx] > best_fit:
                best_fit = memory_fitness[best_idx]
                best = memory[best_idx].copy()
            history.append(best_fit)
            if verbose:
                print(f"[HC-CSA] Iter {t+1}/{self.itermax} → Best F1 = {best_fit:.4f}")

        out = {
            "best_log": {"C": float(best[0]), "gamma": float(best[1])},
            "best_f1": float(best_fit),
            "history": [float(h) for h in history]
        }
        fname = os.path.join(save_dir, f"hc_csa_run_{np.random.randint(10**6)}.joblib")
        joblib.dump(out, fname)
        if verbose:
            print(f"[HC-CSA] Finished. Best params: C={best[0]:.6f}, gamma={best[1]:.6f}, F1={best_fit:.6f}")
            print(f"[HC-CSA] Results saved to {fname}")
        return best, best_fit, history, fname


if __name__ == "__main__":
    pass
