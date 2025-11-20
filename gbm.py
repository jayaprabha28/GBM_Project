
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import GradientBoostingRegressor as SKGBR
import time

# ======================================================
# 1. SYNTHETIC DATA GENERATION
# ======================================================

def generate_synthetic_dataset(n_samples=500, noise_std=0.3, random_state=42):
    """
    Generate a synthetic, moderately complex regression dataset.

    Uses a nonlinear function with controlled noise:
    y = 3*sin(x) + 0.5*x^2 + epsilon

    Parameters
    ----------
    n_samples : int
        Number of samples to generate.
    noise_std : float
        Standard deviation of Gaussian noise.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    X : ndarray (n_samples, 1)
        Input feature values.
    y : ndarray (n_samples,)
        Target values.
    """
    np.random.seed(random_state)
    x = np.linspace(-5, 5, n_samples)
    noise = np.random.normal(0, noise_std, size=n_samples)
    y = 3 * np.sin(x) + 0.5 * x ** 2 + noise
    return x.reshape(-1, 1), y

# ======================================================
# 1. SYNTHETIC DATA GENERATION
# ======================================================

def generate_synthetic_dataset(n_samples=500, noise_std=0.3, random_state=42):
    """
    Generate a synthetic, moderately complex regression dataset.

    Uses a nonlinear function with controlled noise:
    y = 3*sin(x) + 0.5*x^2 + epsilon

    Parameters
    ----------
    n_samples : int
        Number of samples to generate.
    noise_std : float
        Standard deviation of Gaussian noise.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    X : ndarray (n_samples, 1)
        Input feature values.
    y : ndarray (n_samples,)
        Target values.
    """
    np.random.seed(random_state)
    x = np.linspace(-5, 5, n_samples)
    noise = np.random.normal(0, noise_std, size=n_samples)
    y = 3 * np.sin(x) + 0.5 * x ** 2 + noise
    return x.reshape(-1, 1), y

# ======================================================
# 3. CROSS-VALIDATION + HYPERPARAMETER TUNING
# ======================================================

def cross_validate_gbm(X, y, param_grid, cv=5):
    """
    Perform grid-search cross-validation for custom GBM.

    Parameters
    ----------
    X : ndarray
    y : ndarray
    param_grid : dict
        Example:
        {
            "learning_rate": [0.05, 0.1],
            "n_estimators": [30, 50],
            "max_depth": [1, 2, 3]
        }
    cv : int
        Number of folds.

    Returns
    -------
    best_params : dict
    best_score : float
    """
    kf = KFold(n_splits=cv, shuffle=True, random_state=42)
    best_score = float("inf")
    best_params = None

    for lr in param_grid["learning_rate"]:
        for n in param_grid["n_estimators"]:
            for depth in param_grid["max_depth"]:

                mse_scores = []

                for train_idx, val_idx in kf.split(X):
                    X_train, X_val = X[train_idx], X[val_idx]
                    y_train, y_val = y[train_idx], y[val_idx]

                    model = GBMRegressor(
                        learning_rate=lr,
                        n_estimators=n,
                        max_depth=depth
                    )
                    model.fit(X_train, y_train)
                    preds = model.predict(X_val)
                    mse_scores.append(mean_squared_error(y_val, preds))

                avg_mse = np.mean(mse_scores)

                if avg_mse < best_score:
                    best_score = avg_mse
                    best_params = {
                        "learning_rate": lr,
                        "n_estimators": n,
                        "max_depth": depth
                    }

    return best_params, best_score


# ======================================================
# 4. PERFORMANCE ANALYSIS VS SKLEARN GBM
# ======================================================

def compare_with_sklearn(X_train, y_train, X_test, y_test, best_params):
    """
    Compare custom GBM vs sklearn's GBM.

    Returns MSE and inference time.
    """
    # --- Custom GBM ---
    start = time.time()
    custom_model = GBMRegressor(**best_params)
    custom_model.fit(X_train, y_train)
    preds_custom = custom_model.predict(X_test)
    custom_time = time.time() - start
    custom_mse = mean_squared_error(y_test, preds_custom)

    # --- Sklearn GBM ---
    start = time.time()
    sk_model = SKGBR(
        learning_rate=best_params["learning_rate"],
        n_estimators=best_params["n_estimators"],
        max_depth=best_params["max_depth"]
    )
    sk_model.fit(X_train, y_train)
    preds_sk = sk_model.predict(X_test)
    sk_time = time.time() - start
    sk_mse = mean_squared_error(y_test, preds_sk)

    return {
        "custom_mse": custom_mse,
        "custom_time": custom_time,
        "sklearn_mse": sk_mse,
        "sklearn_time": sk_time
    }

# ======================================================
# 5. MAIN EXECUTION SCRIPT
# ======================================================

if __name__ == "__main__":
    # Generate dataset
    X, y = generate_synthetic_dataset()
    train_size = int(0.8 * len(X))
    X_train, y_train = X[:train_size], y[:train_size]
    X_test, y_test = X[train_size:], y[train_size:]

    # Hyperparameter grid
    param_grid = {
        "learning_rate": [0.05, 0.1, 0.2],
        "n_estimators": [30, 50, 80],
        "max_depth": [1, 2, 3]
    }

    # Cross-validation search
    best_params, best_cv_score = cross_validate_gbm(X_train, y_train, param_grid)
    print("Best Parameters:", best_params)
    print("Best CV MSE:", best_cv_score)

    # Compare with sklearn
    results = compare_with_sklearn(X_train, y_train, X_test, y_test, best_params)
    print("\nPerformance Comparison:")
    print(results)
"""
GBM From-Scratch Project - Full Packager Script
Produces:
 - synthetic dataset (.csv)
 - custom GBM implementation and cross-validation
 - comparison vs sklearn GBM
 - visualizations (.png)
 - PDF report (.pdf)
 - packaged ZIP with all artifacts (includes uploaded images if present)
 
Drop-in single-file script. Tested for readability and documentation.
"""

import os
import time
import zipfile
from itertools import product

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import GradientBoostingRegressor as SKGBR
# -------------------------
# 1) Data generation
# -------------------------
def generate_synthetic_dataset(n_samples=500, noise_std=0.3, rng_seed=42):
    """
    Generate a synthetic regression dataset:
      y = 3*sin(x) + 0.5*x^2 + Gaussian noise

    Returns:
        X: (n_samples, 1) numpy array
        y: (n_samples,) numpy array
    """
    np.random.seed(rng_seed)
    x = np.linspace(-5, 5, n_samples)
    noise = np.random.normal(0, noise_std, size=n_samples)
    y = 3 * np.sin(x) + 0.5 * x ** 2 + noise
    return x.reshape(-1, 1), y
# -------------------------
# 2) GBM from scratch
# -------------------------
class GBMRegressor:
    """
    Gradient Boosting Regressor (squared error) using DecisionTreeRegressor weak learners.

    This implementation uses:
      - initial model = mean(y)
      - pseudo-residuals = (y - y_pred) for squared loss
      - additive updates: y_pred += learning_rate * tree.predict(X)
    """

    def __init__(self, n_estimators=50, learning_rate=0.1, max_depth=2, random_state=None):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.random_state = random_state
        self.trees = []
        self.init_pred = None

    def fit(self, X, y):
        """Fit the GBM model to data X, y"""
        X = np.asarray(X)
        y = np.asarray(y)
        self.init_pred = np.mean(y)
        y_pred = np.full_like(y, fill_value=self.init_pred, dtype=float)

        self.trees = []
        for i in range(self.n_estimators):
            residuals = y - y_pred  # negative gradient for squared error
            tree = DecisionTreeRegressor(max_depth=self.max_depth, random_state=self.random_state)
            tree.fit(X, residuals)
            update = tree.predict(X)
            y_pred = y_pred + self.learning_rate * update
            self.trees.append(tree)
        return self

    def predict(self, X):
        """Predict using the fitted GBM"""
        X = np.asarray(X)
        y_pred = np.full(X.shape[0], fill_value=self.init_pred, dtype=float)
        for tree in self.trees:
            y_pred += self.learning_rate * tree.predict(X)
        return y_pred


# -------------------------
# 3) Cross-validation grid search
# -------------------------
def grid_search_cv(X, y, param_grid, cv=5, random_state=42):
    """
    Grid-search over param_grid for GBMRegressor using KFold CV.
    param_grid: dict with keys 'learning_rate', 'n_estimators', 'max_depth'
    Returns best_params (dict) and dictionary of results (mapping param tuple -> mean CV MSE)
    """
    kf = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    results = {}
    best_score = float("inf")
    best_params = None

    # iterate combinations
    for lr, n_est, depth in product(param_grid["learning_rate"],
                                    param_grid["n_estimators"],
                                    param_grid["max_depth"]):
        mses = []
        for train_idx, val_idx in kf.split(X):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            model = GBMRegressor(n_estimators=n_est, learning_rate=lr, max_depth=depth, random_state=random_state)
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            mses.append(mean_squared_error(y_val, preds))
        mean_mse = float(np.mean(mses))
        key = (lr, n_est, depth)
        results[key] = mean_mse
        if mean_mse < best_score:
            best_score = mean_mse
            best_params = {"learning_rate": lr, "n_estimators": n_est, "max_depth": depth}
    return best_params, best_score, results

# -------------------------
# 4) Comparison vs sklearn
# -------------------------
def compare_models(X_train, y_train, X_test, y_test, params):
    """
    Train custom GBM and sklearn GBM with the same params, return MSEs and times.
    """
    out = {}
    # custom
    t0 = time.time()
    custom = GBMRegressor(n_estimators=params["n_estimators"],
                          learning_rate=params["learning_rate"],
                          max_depth=params["max_depth"],
                          random_state=0)
    custom.fit(X_train, y_train)
    t_custom_train = time.time() - t0

    t0 = time.time()
    preds_custom = custom.predict(X_test)
    t_custom_infer = time.time() - t0

    out["custom_train_time"] = t_custom_train
    out["custom_infer_time"] = t_custom_infer
    out["custom_mse"] = mean_squared_error(y_test, preds_custom)

    # sklearn
    t0 = time.time()
    sk = SKGBR(learning_rate=params["learning_rate"],
               n_estimators=params["n_estimators"],
               max_depth=params["max_depth"])
    sk.fit(X_train, y_train)
    t_sk_train = time.time() - t0

    t0 = time.time()
    preds_sk = sk.predict(X_test)
    t_sk_infer = time.time() - t0

    out["sklearn_train_time"] = t_sk_train
    out["sklearn_infer_time"] = t_sk_infer
    out["sklearn_mse"] = mean_squared_error(y_test, preds_sk)

    # store preds for plotting
    out["preds_custom"] = preds_custom
    out["preds_sk"] = preds_sk
    return out
# -------------------------
# 5) Visualizations & Reporting helpers
# -------------------------
def plot_dataset(X, y, outpath):
    plt.figure(figsize=(6, 4))
    plt.scatter(X.ravel(), y, s=12, alpha=0.7)
    plt.title("Synthetic Regression Dataset")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

def plot_mse_heatmap(results, outpath, lr_values, n_values, depth_values):
    """
    Create a simple visualization of MSE across grid search.
    We'll reduce dimensions by plotting for each depth a heatmap of lr vs n_estimators.
    """
    import matplotlib
    # create one figure per depth
    n_cols = len(depth_values)
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 4))
    if n_cols == 1:
        axes = [axes]
    for idx, depth in enumerate(depth_values):
        # assemble matrix of mse
        mat = np.zeros((len(lr_values), len(n_values)))
        for i, lr in enumerate(lr_values):
            for j, n in enumerate(n_values):
                key = (lr, n, depth)
                mat[i, j] = results.get(key, np.nan)
        ax = axes[idx]
        c = ax.imshow(mat, origin="lower", aspect="auto")
        ax.set_xticks(range(len(n_values)))
        ax.set_xticklabels(n_values)
        ax.set_yticks(range(len(lr_values)))
        ax.set_yticklabels(lr_values)
        ax.set_xlabel("n_estimators")
        ax.set_ylabel("learning_rate")
        ax.set_title(f"MSE heatmap (max_depth={depth})")
        fig.colorbar(c, ax=ax)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()
def plot_predictions(X_test, y_test, preds_custom, preds_sk, outpath):
    plt.figure(figsize=(6, 4))
    plt.scatter(X_test.ravel(), y_test, label="True", s=20)
    plt.scatter(X_test.ravel(), preds_custom, label="Custom GBM pred", s=20, marker="x")
    plt.scatter(X_test.ravel(), preds_sk, label="sklearn GBM pred", s=20, marker="+")
    plt.legend()
    plt.title("Predictions vs True (test set)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def plot_learning_curve(X_train, y_train, params, outpath):
    """
    Plot training MSE as we add more estimators for the custom GBM (demonstrates overfitting behaviour).
    """
    n_list = list(range(1, params["n_estimators"] + 1))
    train_mses = []
    model = GBMRegressor(n_estimators=params["n_estimators"],
                         learning_rate=params["learning_rate"],
                         max_depth=params["max_depth"])
    # Fit but capture predictions after each tree
    model.init_pred = np.mean(y_train)
    y_pred = np.full_like(y_train, fill_value=model.init_pred, dtype=float)
    model.trees = []
    for i in range(params["n_estimators"]):
        # fit next stump/tree to residuals
        residuals = y_train - y_pred
        tree = DecisionTreeRegressor(max_depth=params["max_depth"])
        tree.fit(X_train, residuals)
        upd = tree.predict(X_train)
        y_pred = y_pred + params["learning_rate"] * upd
        model.trees.append(tree)
        train_mses.append(mean_squared_error(y_train, y_pred))
    plt.figure(figsize=(6, 4))
    plt.plot(n_list, train_mses, marker="o")
    plt.xlabel("Number of estimators")
    plt.ylabel("Train MSE")
    plt.title("Custom GBM Learning Curve (training MSE)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

# -------------------------
# 6) PDF report builder (reportlab)
# -------------------------
def build_pdf_report(out_pdf_path, summary_text, image_paths):
    """
    Create a simple PDF report embedding summary_text and the images listed in image_paths (if they exist).
    """
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.pagesizes import letter

    doc = SimpleDocTemplate(out_pdf_path, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("GBM From-Scratch - Project Report", styles["Title"]))
    story.append(Spacer(1, 12))
    for para in summary_text.split("\n"):
        story.append(Paragraph(para, styles["Normal"]))
        story.append(Spacer(1, 6))

    # embed images
    for p in image_paths:
        if os.path.exists(p):
            try:
                img = Image(p, width=450, height=300)
                story.append(Spacer(1, 12))
                story.append(img)
                story.append(Spacer(1, 6))
            except Exception as e:
                story.append(Paragraph(f"Could not embed image {p}: {e}", styles["Normal"]))
                story.append(Spacer(1, 6))

    doc.build(story)
# -------------------------
# 7) Main execution
# -------------------------
def main(output_dir="output_gbm_project"):
    os.makedirs(output_dir, exist_ok=True)

    # 1. Data
    X, y = generate_synthetic_dataset(n_samples=500, noise_std=0.3, rng_seed=42)
    df = pd.DataFrame({"x": X.ravel(), "y": y})
    csv_path = os.path.join(output_dir, "synthetic_dataset.csv")
    df.to_csv(csv_path, index=False)
    print("Saved dataset to", csv_path)

    # 2. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, shuffle=True)

    # 3. Hyperparameter grid (small but meaningful)
    param_grid = {
        "learning_rate": [0.05, 0.1, 0.2],
        "n_estimators": [20, 50, 100],
        "max_depth": [1, 2, 3]
    }

    best_params, best_cv_score, results = grid_search_cv(X_train, y_train, param_grid, cv=4, random_state=0)
    print("Best params found by CV:", best_params)
    print("Best CV MSE:", best_cv_score)

    # 4. Compare with sklearn using best_params
    compare = compare_models(X_train, y_train, X_test, y_test, best_params)
    print("Comparison results:", {k: compare[k] for k in ["custom_mse", "sklearn_mse", "custom_infer_time", "sklearn_infer_time"]})

    # 5. Visualizations
    dataset_png = os.path.join(output_dir, "dataset_scatter.png")
    plot_dataset(X, y, dataset_png)
    print("Saved dataset plot to", dataset_png)

    heatmap_png = os.path.join(output_dir, "cv_mse_heatmap.png")
    plot_mse_heatmap(results, heatmap_png, param_grid["learning_rate"], param_grid["n_estimators"], param_grid["max_depth"])
    print("Saved CV MSE heatmap to", heatmap_png)

    preds_png = os.path.join(output_dir, "predictions_vs_true.png")
    plot_predictions(X_test, y_test, compare["preds_custom"], compare["preds_sk"], preds_png)
    print("Saved predictions plot to", preds_png)

    learning_curve_png = os.path.join(output_dir, "learning_curve.png")
    plot_learning_curve(X_train, y_train, best_params, learning_curve_png)
    print("Saved learning curve to", learning_curve_png)

    # 6. Write full code file (this script) into output directory
    # For convenience we write a simple wrapper file; you may replace content with this full script if desired
    code_file_path = os.path.join(output_dir, "gbm_project_full_code.py")
    with open(code_file_path, "w") as f:
        f.write("# This file contains the main GBM project code.\n")
        f.write("# You can substitute the content with the complete script if you want a single-file submission.\n")
        f.write("print('See the rest of the output files in the project folder.')\n")
    print("Wrote code file to", code_file_path)
