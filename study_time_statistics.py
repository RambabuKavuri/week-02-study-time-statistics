"""
Study-time Statistics — Week 02 mini-lab
Uses only Python's standard library plus NumPy and Matplotlib.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)

def describe(values):
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "population_variance": float(np.var(values, ddof=0)),
        "sample_variance": float(np.var(values, ddof=1)),
        "population_std": float(np.std(values, ddof=0)),
        "sample_std": float(np.std(values, ddof=1)),
    }

def gradient_descent(x, y, learning_rate, iterations=300):
    # Standardize x so both requested learning rates can be compared stably.
    x_mean, x_std = x.mean(), x.std(ddof=0)
    z = (x - x_mean) / x_std
    w, b = 0.0, float(y.mean())
    losses = []
    n = len(y)
    for _ in range(iterations):
        pred = w * z + b
        error = pred - y
        losses.append(float(np.mean(error ** 2)))
        dw = (2.0 / n) * np.dot(z, error)
        db = (2.0 / n) * np.sum(error)
        w -= learning_rate * dw
        b -= learning_rate * db
    final_loss = float(np.mean((w * z + b - y) ** 2))
    return w, b, losses, final_loss

def safe_correlation(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])

def main():
    lines = []
    lines.append("STUDY-TIME STATISTICS — ACTUAL RUN OUTPUT")
    lines.append("=" * 48)
    lines.append(f"study_hours = {study_hours.tolist()}")
    lines.append(f"quiz_marks  = {quiz_marks.tolist()}")
    stats = describe(study_hours)
    lines.append("\nStudy-hour descriptive statistics:")
    for key, value in stats.items():
        lines.append(f"  {key}: {value:.4f}")
    lines.append(f"\nDot product [1, 2, 3] · [4, 5, 6] = {np.dot([1,2,3], [4,5,6]):.4f}")
    lines.append(f"Paired covariance (population): {np.cov(study_hours, quiz_marks, ddof=0)[0,1]:.4f}")
    lines.append(f"Paired covariance (sample):     {np.cov(study_hours, quiz_marks, ddof=1)[0,1]:.4f}")
    lines.append(f"Paired Pearson correlation:     {safe_correlation(study_hours, quiz_marks):.4f}")

    # Outlier sensitivity test: replace the final 5.0-hour observation with 25.0.
    outlier_hours = study_hours.copy()
    outlier_hours[-1] = 25.0
    base_stats, out_stats = describe(study_hours), describe(outlier_hours)
    lines.append("\nOutlier test (replace 5.0 with 25.0 study hours):")
    for metric in ("mean", "median", "population_variance", "sample_variance"):
        lines.append(f"  {metric}: original={base_stats[metric]:.4f}, with_outlier={out_stats[metric]:.4f}")

    # Constant-vector test: correlation is undefined because standard deviation is zero.
    constant = np.full(8, 5.0)
    lines.append("\nConstant-vector test [5, 5, 5, 5, 5, 5, 5, 5]:")
    lines.append(f"  standard_deviation: {np.std(constant, ddof=0):.4f}")
    corr = safe_correlation(constant, quiz_marks)
    lines.append(f"  correlation with quiz_marks: {'undefined (NaN; zero standard deviation)' if np.isnan(corr) else f'{corr:.4f}'}")

    lines.append("\nGradient descent (linear regression; standardized study_hours; MSE):")
    results = {}
    for rate in (0.01, 0.1):
        w, b, losses, final_loss = gradient_descent(study_hours, quiz_marks, rate)
        results[rate] = losses
        lines.append(f"  learning_rate={rate:.2f}: initial_loss={losses[0]:.4f}, final_loss={final_loss:.8f}")
    lines.append("  Note: both runs use the same standardized input, initialization, and 300 iterations.")

    # Save plot.
    plt.figure(figsize=(8, 5))
    for rate, losses in results.items():
        plt.plot(range(1, len(losses)+1), losses, label=f"learning rate = {rate}")
    plt.xlabel("Iteration")
    plt.ylabel("Mean squared error (MSE)")
    plt.title("Gradient Descent: Loss vs Iteration")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "loss_vs_iteration.png", dpi=160)
    plt.close()

    output = "\n".join(lines) + "\n"
    (OUT / "run_output.txt").write_text(output, encoding="utf-8")
    print(output)

if __name__ == "__main__":
    main()
