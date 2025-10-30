# # # src/csa.py
# # import numpy as np
# # from tqdm import trange
# # import random

# # class CSA:
# #     def __init__(self, fitness_fn, dim, bounds, ncrows=30, itermax=100,
# #                  flight_length=1.0, awareness_prob=0.1, seed=42, verbose=False):
# #         """
# #         bounds: list of (low, high) for each dim
# #         fitness_fn: function(x_vec) -> fitness (higher better)
# #         """
# #         self.fitness_fn = fitness_fn
# #         self.dim = dim
# #         self.bounds = np.array(bounds)
# #         self.ncrows = ncrows
# #         self.itermax = itermax
# #         self.fl = flight_length
# #         self.ap = awareness_prob
# #         self.seed = seed
# #         self.verbose = verbose
# #         np.random.seed(seed)
# #         random.seed(seed)

# #     def initialize(self):
# #         low = self.bounds[:,0]
# #         high = self.bounds[:,1]
# #         self.pos = np.random.uniform(low, high, size=(self.ncrows, self.dim))
# #         self.memory = self.pos.copy()
# #         self.memory_fitness = np.array([self.fitness_fn(p) for p in self.memory])

# #     def clip(self, x):
# #         return np.minimum(np.maximum(x, self.bounds[:,0]), self.bounds[:,1])

# #     def run(self, hc_callback=None, hc_interval=5):
# #         self.initialize()
# #         best_idx = np.argmax(self.memory_fitness)
# #         best = self.memory[best_idx].copy()
# #         best_fit = self.memory_fitness[best_idx]
# #         history = []
# #         for t in trange(self.itermax, desc="CSA iters", disable=not self.verbose):
# #             for i in range(self.ncrows):
# #                 j = np.random.randint(0, self.ncrows)
# #                 while j == i:
# #                     j = np.random.randint(0, self.ncrows)
# #                 r = np.random.rand()
# #                 if r >= self.ap:
# #                     rand = np.random.rand(self.dim)
# #                     new_pos = self.pos[i] + self.fl * rand * (self.memory[j] - self.pos[i])
# #                 else:
# #                     low = self.bounds[:,0]
# #                     high = self.bounds[:,1]
# #                     new_pos = np.random.uniform(low, high, size=self.dim)
# #                 new_pos = self.clip(new_pos)
# #                 new_fit = self.fitness_fn(new_pos)
# #                 if new_fit > self.memory_fitness[i]:
# #                     self.memory[i] = new_pos
# #                     self.memory_fitness[i] = new_fit
# #                 self.pos[i] = new_pos
# #             # optionally run HC via callback
# #             if hc_callback is not None and ((t+1) % hc_interval == 0):
# #                 self.memory, self.memory_fitness = hc_callback(self.memory, self.memory_fitness)
# #             best_idx = np.argmax(self.memory_fitness)
# #             best = self.memory[best_idx].copy()
# #             best_fit = self.memory_fitness[best_idx]
# #             history.append(best_fit)
# #         return best, best_fit, history


# # src/csa.py
# import numpy as np
# import random
# from svm_wrapper import train_svm

# class CrowSearchAlgorithm:
#     """
#     Basic Crow Search Algorithm for SVM hyperparameter optimization.
#     Each crow represents a solution [C, gamma].
#     """

#     def __init__(self, X, y, n_crows=10, flight_length=2.0, awareness_prob=0.1,
#                  max_iter=10, bounds=None, random_state=42):
#         self.X = X
#         self.y = y
#         self.n_crows = n_crows
#         self.flight_length = flight_length
#         self.awareness_prob = awareness_prob
#         self.max_iter = max_iter
#         self.random_state = random_state
#         self.bounds = bounds if bounds else {"C": (0.1, 100), "gamma": (1e-4, 1)}

#         np.random.seed(random_state)
#         random.seed(random_state)

#     def initialize_population(self):
#         """Randomly initialize crow positions and memory (their best positions)."""
#         population = np.zeros((self.n_crows, 2))
#         for i in range(self.n_crows):
#             population[i, 0] = np.random.uniform(*self.bounds["C"])
#             population[i, 1] = np.random.uniform(*self.bounds["gamma"])
#         memory = population.copy()
#         return population, memory

#     def fitness_function(self, C, gamma):
#         """Evaluate a crow's position using SVM F1-score."""
#         result = train_svm(self.X, self.y, C=C, gamma=gamma, test_size=0.2)
#         return result["f1"]

#     def optimize(self):
#         """Run the Crow Search Algorithm."""
#         pop, memory = self.initialize_population()
#         fitness = np.zeros(self.n_crows)

#         # Evaluate initial fitness
#         for i in range(self.n_crows):
#             fitness[i] = self.fitness_function(pop[i, 0], pop[i, 1])

#         best_idx = np.argmax(fitness)
#         best_pos = pop[best_idx].copy()
#         best_fit = fitness[best_idx]

#         print(f"[CSA] Initialized with best F1: {best_fit:.4f}")

#         # Main loop
#         for t in range(self.max_iter):
#             for i in range(self.n_crows):
#                 j = np.random.randint(0, self.n_crows)
#                 r = np.random.rand()

#                 if r > self.awareness_prob:
#                     new_pos = pop[i] + self.flight_length * np.random.rand() * (memory[j] - pop[i])
#                 else:
#                     new_pos = np.random.uniform(
#                         [self.bounds["C"][0], self.bounds["gamma"][0]],
#                         [self.bounds["C"][1], self.bounds["gamma"][1]]
#                     )

#                 # Apply bounds
#                 new_pos[0] = np.clip(new_pos[0], *self.bounds["C"])
#                 new_pos[1] = np.clip(new_pos[1], *self.bounds["gamma"])

#                 # Evaluate
#                 new_fit = self.fitness_function(new_pos[0], new_pos[1])

#                 # Greedy update
#                 if new_fit > fitness[i]:
#                     pop[i] = new_pos
#                     memory[i] = new_pos
#                     fitness[i] = new_fit

#             # Track the best
#             best_idx = np.argmax(fitness)
#             if fitness[best_idx] > best_fit:
#                 best_fit = fitness[best_idx]
#                 best_pos = pop[best_idx].copy()

#             print(f"[CSA] Iter {t+1}/{self.max_iter} → Best F1 = {best_fit:.4f}")

#         print(f"[CSA] Optimization complete → Best params: C={best_pos[0]:.4f}, gamma={best_pos[1]:.4f}")
#         return best_pos, best_fit
        

# # ------------------------------------------------------------------
# # Quick standalone test
# # ------------------------------------------------------------------
# if __name__ == "__main__":
#     import os
#     import joblib
#     import pandas as pd
#     from data_loader import load_nsl_kdd
#     from preprocess import fit_preprocessors, transform
#     from sklearn.preprocessing import LabelEncoder

#     base = os.path.join("data", "NSL-KDD")
#     tr, te = load_nsl_kdd(
#         os.path.join(base, "KDDTrain+.txt"),
#         os.path.join(base, "KDDTest+.txt")
#     )

#     # 🧩 Ensure a single label column
#     if "f41" in tr.columns:
#         tr.rename(columns={"f41": "label"}, inplace=True)
#     # Remove duplicates
#     tr = tr.loc[:, ~tr.columns.duplicated()]

#     # Confirm shape
#     print("[INFO] Train shape:", tr.shape)

#     # Define categorical columns
#     cat_cols = ["f1", "f2", "f3"]

#     # Fit preprocessors
#     encoders, scaler = fit_preprocessors(tr, categorical_cols=cat_cols)
#     X, y, feats = transform(tr, categorical_cols=cat_cols, encoders=encoders, scaler=scaler)

#     # Ensure y is 1D (Series or array)
#     if isinstance(y, pd.DataFrame):
#         y = y.squeeze()  # flatten to 1D
#     elif len(y.shape) > 1:
#         y = y[:, 0]

#     # Encode string labels
#     le = LabelEncoder()
#     y_enc = le.fit_transform(y)

#     # Save label encoder
#     os.makedirs("experiments/preprocessors", exist_ok=True)
#     joblib.dump(le, "experiments/preprocessors/le_label.joblib")

#     # Initialize and test CSA
#     csa = CrowSearchAlgorithm(X, y_enc, n_crows=5, max_iter=3)
#     best_params, best_fit = csa.optimize()

#     print("Best Parameters:", best_params, "Best F1:", best_fit)


## 3rd version

# src/csa.py
import numpy as np
import random
from svm_wrapper import train_svm

class CrowSearchAlgorithm:
    """
    Basic Crow Search Algorithm for SVM hyperparameter optimization.
    Each crow represents a solution [C, gamma].
    """

    def __init__(self, X, y, n_crows=10, flight_length=2.0, awareness_prob=0.1,
                 max_iter=10, bounds=None, random_state=42):
        self.X = X
        self.y = y
        self.n_crows = n_crows
        self.flight_length = flight_length
        self.awareness_prob = awareness_prob
        self.max_iter = max_iter
        self.random_state = random_state
        self.bounds = bounds if bounds else {"C": (0.1, 100), "gamma": (1e-4, 1)}

        np.random.seed(random_state)
        random.seed(random_state)

    def initialize_population(self):
        population = np.zeros((self.n_crows, 2))
        for i in range(self.n_crows):
            population[i, 0] = np.random.uniform(*self.bounds["C"])
            population[i, 1] = np.random.uniform(*self.bounds["gamma"])
        memory = population.copy()
        return population, memory

    def fitness_function(self, C, gamma):
        """Evaluate a crow's position using SVM F1-score."""
        result = train_svm(self.X, self.y, C=C, gamma=gamma, test_size=0.2)
        return result["f1"]

    def optimize(self):
        pop, memory = self.initialize_population()
        fitness = np.zeros(self.n_crows)

        # Evaluate initial fitness
        for i in range(self.n_crows):
            fitness[i] = self.fitness_function(pop[i, 0], pop[i, 1])

        best_idx = np.argmax(fitness)
        best_pos = pop[best_idx].copy()
        best_fit = fitness[best_idx]

        print(f"[CSA] Initialized with best F1: {best_fit:.4f}")

        # Main loop
        for t in range(self.max_iter):
            for i in range(self.n_crows):
                j = np.random.randint(0, self.n_crows)
                r = np.random.rand()

                if r > self.awareness_prob:
                    new_pos = pop[i] + self.flight_length * np.random.rand() * (memory[j] - pop[i])
                else:
                    new_pos = np.random.uniform(
                        [self.bounds["C"][0], self.bounds["gamma"][0]],
                        [self.bounds["C"][1], self.bounds["gamma"][1]]
                    )

                # Apply bounds
                new_pos[0] = np.clip(new_pos[0], *self.bounds["C"])
                new_pos[1] = np.clip(new_pos[1], *self.bounds["gamma"])

                # Evaluate
                new_fit = self.fitness_function(new_pos[0], new_pos[1])

                # Greedy update
                if new_fit > fitness[i]:
                    pop[i] = new_pos
                    memory[i] = new_pos
                    fitness[i] = new_fit

            # Track the best
            best_idx = np.argmax(fitness)
            if fitness[best_idx] > best_fit:
                best_fit = fitness[best_idx]
                best_pos = pop[best_idx].copy()

            print(f"[CSA] Iter {t+1}/{self.max_iter} → Best F1 = {best_fit:.4f}")

        print(f"[CSA] Optimization complete → Best params: C={best_pos[0]:.4f}, gamma={best_pos[1]:.4f}")
        return best_pos, best_fit


if __name__ == "__main__":
    # small handheld test omitted for brevity (same as earlier)
    pass
