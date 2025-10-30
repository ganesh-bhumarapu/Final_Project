# # # src/hill_climbing.py
# # import numpy as np

# # def hill_climb_single(x0, fitness_fn, steps=10, step_size=0.05, decay=0.95):
# #     """
# #     Greedy hill-climb starting from x0 (numpy array).
# #     step_size is fractional change applied per-dimension.
# #     """
# #     x_curr = x0.copy()
# #     f_curr = fitness_fn(x_curr)
# #     for s in range(steps):
# #         improved = False
# #         for d in range(len(x_curr)):
# #             delta = np.random.uniform(-step_size, step_size)
# #             x_try = x_curr.copy()
# #             x_try[d] = x_try[d] * (1.0 + delta)
# #             f_try = fitness_fn(x_try)
# #             if f_try > f_curr:
# #                 x_curr = x_try
# #                 f_curr = f_try
# #                 improved = True
# #         step_size *= decay
# #         if not improved:
# #             # optional early break if no improvement
# #             pass
# #     return x_curr, f_curr

# # def hc_callback_factory(fitness_fn, top_k=5, steps=10, step_size=0.05, decay=0.95):
# #     def callback(memory, memory_fitness):
# #         # memory: array (ncrows, dim)
# #         idx_sorted = np.argsort(memory_fitness)[::-1]
# #         for idx in idx_sorted[:top_k]:
# #             x = memory[idx]
# #             x_new, f_new = hill_climb_single(x, fitness_fn, steps=steps, step_size=step_size, decay=decay)
# #             if f_new > memory_fitness[idx]:
# #                 memory[idx] = x_new
# #                 memory_fitness[idx] = f_new
# #         return memory, memory_fitness
# #     return callback



# # src/hill_climbing.py
# import numpy as np
# from svm_wrapper import train_svm


# class HillClimbingOptimizer:
#     """
#     Hill Climbing algorithm to refine the best SVM hyperparameters
#     found by the Crow Search Algorithm (CSA).
#     """

#     def __init__(self, X, y, init_params, bounds=None, step_size=0.5, max_iter=10):
#         self.X = X
#         self.y = y
#         self.params = np.array(init_params, dtype=float)
#         self.bounds = bounds if bounds else {"C": (0.1, 100), "gamma": (1e-4, 1)}
#         self.step_size = step_size
#         self.max_iter = max_iter

#     def fitness_function(self, C, gamma):
#         """Evaluate SVM F1-score for given C, gamma."""
#         result = train_svm(self.X, self.y, C=C, gamma=gamma, test_size=0.2)
#         return result["f1"]

#     def optimize(self):
#         """Perform local search around the initial parameters."""
#         current_C, current_gamma = self.params
#         best_fit = self.fitness_function(current_C, current_gamma)

#         print(f"[HC] Starting from C={current_C:.4f}, gamma={current_gamma:.4f}, F1={best_fit:.4f}")

#         for i in range(self.max_iter):
#             # Generate a neighbor by adding a small random change
#             new_C = current_C + np.random.uniform(-self.step_size, self.step_size)
#             new_gamma = current_gamma + np.random.uniform(-self.step_size, self.step_size)

#             # Apply bounds
#             new_C = np.clip(new_C, *self.bounds["C"])
#             new_gamma = np.clip(new_gamma, *self.bounds["gamma"])

#             # Evaluate new position
#             new_fit = self.fitness_function(new_C, new_gamma)

#             # Accept if improved
#             if new_fit > best_fit:
#                 current_C, current_gamma = new_C, new_gamma
#                 best_fit = new_fit
#                 print(f"[HC] Iter {i+1}/{self.max_iter}: Improved → F1={best_fit:.4f}")
#             else:
#                 print(f"[HC] Iter {i+1}/{self.max_iter}: No improvement (F1={new_fit:.4f})")

#         print(f"[HC] Finished → Best C={current_C:.4f}, gamma={current_gamma:.4f}, F1={best_fit:.4f}")
#         return np.array([current_C, current_gamma]), best_fit


# # ------------------------------------------------------------------
# # Quick standalone test (run directly)
# # ------------------------------------------------------------------
# if __name__ == "__main__":
#     import os
#     import pandas as pd
#     import joblib
#     from data_loader import load_nsl_kdd
#     from preprocess import fit_preprocessors, transform
#     from sklearn.preprocessing import LabelEncoder

#     # Load dataset
#     base = os.path.join("data", "NSL-KDD")
#     tr, te = load_nsl_kdd(
#         os.path.join(base, "KDDTrain+.txt"),
#         os.path.join(base, "KDDTest+.txt")
#     )

#     # Ensure label column is correctly named
#     if "f41" in tr.columns:
#         tr.rename(columns={"f41": "label"}, inplace=True)

#     # Define categorical features
#     cat_cols = ["f1", "f2", "f3"]

#     # Preprocess
#     encoders, scaler = fit_preprocessors(tr, categorical_cols=cat_cols)
#     X, y, feats = transform(tr, categorical_cols=cat_cols, encoders=encoders, scaler=scaler)

#     # Ensure y is 1D
#     if isinstance(y, pd.DataFrame):
#         y = y.iloc[:, 0]
#     import numpy as np
#     if isinstance(y, np.ndarray) and y.ndim > 1:
#         y = y[:, 0]

#     # Encode labels
#     le = LabelEncoder()
#     y_enc = le.fit_transform(y)

#     # Example starting point (from CSA results)
#     init_params = [73.2262, 0.5987]  # Replace with your CSA output

#     # Use subset for quick testing
#     X_sub, y_sub = X[:5000], y_enc[:5000]

#     # Run Hill Climbing optimizer
#     hc = HillClimbingOptimizer(
#         X_sub,
#         y_sub,
#         init_params=init_params,
#         step_size=0.3,
#         max_iter=5
#     )

#     best_params, best_fit = hc.optimize()

#     print("\n[HC] Final best params:", best_params)
#     print("[HC] Final F1:", best_fit)


# src/hill_climbing.py
import numpy as np
from svm_wrapper import train_svm

class HillClimbingOptimizer:
    """
    Hill Climbing algorithm to refine SVM hyperparameters.
    Works in raw (C, gamma) space.
    """

    def __init__(self, X, y, init_params, bounds=None, step_size=0.5, max_iter=10):
        self.X = X
        self.y = y
        self.params = np.array(init_params, dtype=float)
        self.bounds = bounds if bounds else {"C": (0.1, 100), "gamma": (1e-4, 1)}
        self.step_size = step_size
        self.max_iter = max_iter

    def fitness_function(self, C, gamma):
        """Evaluate SVM F1-score for given C, gamma."""
        result = train_svm(self.X, self.y, C=C, gamma=gamma, test_size=0.2)
        return result["f1"]

    def optimize(self):
        current_C, current_gamma = self.params
        best_fit = self.fitness_function(current_C, current_gamma)

        print(f"[HC] Starting from C={current_C:.4f}, gamma={current_gamma:.4f}, F1={best_fit:.4f}")

        for i in range(self.max_iter):
            new_C = current_C + np.random.uniform(-self.step_size, self.step_size)
            new_gamma = current_gamma + np.random.uniform(-self.step_size, self.step_size)

            new_C = np.clip(new_C, *self.bounds["C"])
            new_gamma = np.clip(new_gamma, *self.bounds["gamma"])

            new_fit = self.fitness_function(new_C, new_gamma)

            if new_fit > best_fit:
                current_C, current_gamma = new_C, new_gamma
                best_fit = new_fit
                print(f"[HC] Iter {i+1}/{self.max_iter}: Improved → F1={best_fit:.4f}")
            else:
                print(f"[HC] Iter {i+1}/{self.max_iter}: No improvement (F1={new_fit:.4f})")

        print(f"[HC] Finished → Best C={current_C:.4f}, gamma={current_gamma:.4f}, F1={best_fit:.4f}")
        return np.array([current_C, current_gamma]), best_fit


if __name__ == "__main__":
    pass


