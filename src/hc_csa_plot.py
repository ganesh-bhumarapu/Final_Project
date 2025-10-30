# src/hc_csa_plot.py
import os
import joblib
import matplotlib.pyplot as plt

def plot_convergence(log_file, save_dir="experiments/plots"):
    """
    Plot the convergence (F1 over iterations) from a saved HC-CSA log.
    """
    os.makedirs(save_dir, exist_ok=True)

    # Load saved run data
    data = joblib.load(log_file)
    history = data["history"]
    best_f1 = data["best_f1"]
    best_params = data["best_log"]

    # Plot
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(history) + 1), history, marker="o", linewidth=2)
    plt.title("HC–CSA Convergence Curve", fontsize=14)
    plt.xlabel("Iteration", fontsize=12)
    plt.ylabel("F1-Score", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()

    # Save plot
    save_path = os.path.join(save_dir, "hc_csa_convergence.png")
    plt.savefig(save_path, dpi=300)
    plt.show()

    print(f"[INFO] Convergence plot saved → {save_path}")
    print(f"[INFO] Best F1: {best_f1:.4f}, Params: C={best_params['C']:.4f}, gamma={best_params['gamma']:.4f}")


# Quick manual test
if __name__ == "__main__":
    # Replace with your actual saved joblib file name
    log_path = os.path.join("experiments", "logs", "hc_csa_run_77505.joblib")

    if os.path.exists(log_path):
        plot_convergence(log_path)
    else:
        print("[ERROR] Log file not found. Please check experiments/logs/")
