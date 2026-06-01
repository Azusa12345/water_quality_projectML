# -*- coding: utf-8 -*-
"""
Water Quality Prediction System
All-in-one file: data processing, models, evaluation, visualization, utils, GUI, main
@author: Zixin  (GUI enhanced by Mingyang Xia & Suzi Wang)
"""

import os
import sys
import numpy as np
import scipy.io
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator
import joblib
import tkinter as tk
from tkinter import messagebox, font
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import norm as sp_norm

# ── Global matplotlib style (academic white) ────────────────────────────────
matplotlib.rcParams.update({
    "font.family"       : "serif",
    "font.serif"        : ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset"  : "stix",
    "axes.spines.top"   : False,
    "axes.spines.right" : False,
    "axes.linewidth"    : 0.8,
    "axes.labelsize"    : 11,
    "axes.titlesize"    : 12,
    "axes.titleweight"  : "bold",
    "axes.titlepad"     : 10,
    "xtick.labelsize"   : 9,
    "ytick.labelsize"   : 9,
    "xtick.direction"   : "in",
    "ytick.direction"   : "in",
    "xtick.major.size"  : 4,
    "ytick.major.size"  : 4,
    "legend.fontsize"   : 9,
    "legend.frameon"    : True,
    "legend.framealpha" : 0.9,
    "legend.edgecolor"  : "#cccccc",
    "figure.dpi"        : 120,
    "figure.facecolor"  : "white",
    "savefig.dpi"       : 300,
    "savefig.bbox"      : "tight",
    "lines.linewidth"   : 1.6,
})

# Colour palette (academic - muted, print-friendly)
C = {
    "blue"   : "#2166AC",
    "red"    : "#D6604D",
    "green"  : "#4DAC26",
    "orange" : "#E08214",
    "grey"   : "#888888",
    "light"  : "#D1E5F0",
    "dark"   : "#1A1A2E",
}


# =============================================================
# SECTION 1: DATA PROCESSING
# =============================================================

def load_data(path=None):
    print("\n[DATA] Loading dataset...")
    if path is None:
        try:
            base = os.path.dirname(os.path.abspath(__file__))
        except NameError:
            base = os.getcwd()
        path = os.path.join(base, "water_dataset.mat")

    try:
        data = scipy.io.loadmat(path)
        print("[DATA] Loaded with scipy (v5/v6 format)")
    except NotImplementedError:
        import h5py
        print("[DATA] Detected v7.3 format, loading with h5py...")
        data = {}
        with h5py.File(path, "r") as f:
            for key in ["X_tr", "X_te", "Y_tr", "Y_te"]:
                data[key] = np.array(f[key]).T
        print("[DATA] h5py load complete")

    def unpack_X(arr):
        pieces = [arr[0, i] for i in range(arr.shape[1])]
        return np.vstack(pieces).astype(np.float64)

    def unpack_Y(arr):
        return arr.T.flatten().astype(np.float64)

    X_tr = unpack_X(data["X_tr"])
    X_te = unpack_X(data["X_te"])
    Y_tr = unpack_Y(data["Y_tr"])
    Y_te = unpack_Y(data["Y_te"])

    print("[DATA] Final shapes:")
    print("X_tr:", X_tr.shape)
    print("Y_tr:", Y_tr.shape)
    print("X_te:", X_te.shape)
    print("Y_te:", Y_te.shape)
    return X_tr, X_te, Y_tr, Y_te


def check_missing(X, Y):
    print("[DATA] Checking missing values...")
    print("X missing:", np.isnan(X).sum())
    print("Y missing:", np.isnan(Y).sum())


def normalize(X_tr, X_te):
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)
    return X_tr, X_te


def fix_target(Y_tr, Y_te):
    if len(Y_tr.shape) > 1 and Y_tr.shape[1] > 1:
        print("[DATA] Multi-output detected -> using first column only")
        Y_tr = Y_tr[:, 0]
        Y_te = Y_te[:, 0]
    return Y_tr, Y_te


# =============================================================
# SECTION 2: MODELS
# =============================================================

class NeuralNetRegressor:
    """
    Fully hand-written neural network for regression.
    Architecture: input -> h1 -> h2 -> 1
    Loss: MSE | Optimizer: Mini-batch SGD with momentum
    """

    def __init__(self, hidden1=64, hidden2=32, lr=0.01, epochs=100,
                 batch_size=256, momentum=0.9, random_state=42):
        self.hidden1      = hidden1
        self.hidden2      = hidden2
        self.lr           = lr
        self.epochs       = epochs
        self.batch_size   = batch_size
        self.momentum     = momentum
        self.random_state = random_state
        self.weights      = {}
        self.loss_curve   = []

    def _relu(self, Z):
        return np.maximum(0, Z)

    def _relu_deriv(self, Z):
        return (Z > 0).astype(np.float64)

    def _init_weights(self, n_input):
        rng = np.random.default_rng(self.random_state)
        h1, h2 = self.hidden1, self.hidden2
        self.weights = {
            "W1": rng.standard_normal((n_input, h1)) * np.sqrt(2.0 / n_input),
            "b1": np.zeros((1, h1)),
            "W2": rng.standard_normal((h1, h2))      * np.sqrt(2.0 / h1),
            "b2": np.zeros((1, h2)),
            "W3": rng.standard_normal((h2, 1))        * np.sqrt(2.0 / h2),
            "b3": np.zeros((1, 1)),
        }
        self.velocity = {k: np.zeros_like(v) for k, v in self.weights.items()}

    def _forward(self, X):
        W1, b1 = self.weights["W1"], self.weights["b1"]
        W2, b2 = self.weights["W2"], self.weights["b2"]
        W3, b3 = self.weights["W3"], self.weights["b3"]
        Z1 = X  @ W1 + b1
        A1 = self._relu(Z1)
        Z2 = A1 @ W2 + b2
        A2 = self._relu(Z2)
        Z3 = A2 @ W3 + b3
        cache = {"X": X, "Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2, "Z3": Z3}
        return Z3, cache

    def _backward(self, Z3, Y_batch, cache):
        m = Y_batch.shape[0]
        X, Z1, A1, Z2, A2 = (cache["X"], cache["Z1"], cache["A1"],
                               cache["Z2"], cache["A2"])
        dZ3 = (2.0 / m) * (Z3 - Y_batch)
        dW3 = A2.T @ dZ3
        db3 = dZ3.sum(axis=0, keepdims=True)
        dA2 = dZ3 @ self.weights["W3"].T
        dZ2 = dA2 * self._relu_deriv(Z2)
        dW2 = A1.T @ dZ2
        db2 = dZ2.sum(axis=0, keepdims=True)
        dA1 = dZ2 @ self.weights["W2"].T
        dZ1 = dA1 * self._relu_deriv(Z1)
        dW1 = X.T @ dZ1
        db1 = dZ1.sum(axis=0, keepdims=True)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}

    def _update(self, grads):
        for key in self.weights:
            self.velocity[key] = (self.momentum * self.velocity[key]
                                  - self.lr * grads[key])
            self.weights[key] += self.velocity[key]

    def fit(self, X, Y):
        X = np.array(X, dtype=np.float64)
        Y = np.array(Y, dtype=np.float64).reshape(-1, 1)
        n_samples, n_input = X.shape
        self._init_weights(n_input)
        self.loss_curve = []

        for epoch in range(self.epochs):
            idx = np.random.default_rng(epoch).permutation(n_samples)
            X_s, Y_s = X[idx], Y[idx]
            epoch_loss, n_batches = 0.0, 0

            for start in range(0, n_samples, self.batch_size):
                X_b = X_s[start: start + self.batch_size]
                Y_b = Y_s[start: start + self.batch_size]
                Z3, cache = self._forward(X_b)
                grads     = self._backward(Z3, Y_b, cache)
                self._update(grads)
                epoch_loss += np.mean((Z3 - Y_b) ** 2)
                n_batches  += 1

            avg_loss = epoch_loss / n_batches
            self.loss_curve.append(avg_loss)
            if (epoch + 1) % 10 == 0:
                print(f"[NN] Epoch {epoch+1:>3}/{self.epochs}  MSE={avg_loss:.6f}")

        print("[NN] Training complete")
        return self

    def predict(self, X):
        X = np.array(X, dtype=np.float64)
        Z3, _ = self._forward(X)
        return Z3.flatten()


def train_nn(X, Y, hidden1=64, hidden2=32, lr=0.01, epochs=100, batch_size=256):
    print("[MODEL] Training Neural Network...")
    model = NeuralNetRegressor(hidden1=hidden1, hidden2=hidden2,
                               lr=lr, epochs=epochs, batch_size=batch_size)
    model.fit(X, Y)
    print("[MODEL] NN training done")
    return model


def train_rf(X, Y):
    """Deeper NN used as the primary model (named train_rf for compatibility)."""
    return train_nn(X, Y, hidden1=128, hidden2=64, lr=0.005,
                    epochs=200, batch_size=256)


def train_lr(X, Y):
    """Hand-written Linear Regression via Normal Equation."""
    print("[MODEL] Training Linear Regression (Normal Equation)...")
    X = np.array(X, dtype=np.float64)
    Y = np.array(Y, dtype=np.float64).ravel()
    X_b   = np.hstack([np.ones((X.shape[0], 1)), X])
    theta = np.linalg.lstsq(X_b, Y, rcond=None)[0]

    class LRModel:
        def __init__(self, theta):
            self.theta = theta
        def predict(self, X):
            X   = np.array(X, dtype=np.float64)
            X_b = np.hstack([np.ones((X.shape[0], 1)), X])
            return X_b @ self.theta

    print("[MODEL] LR training done")
    return LRModel(theta)


# =============================================================
# SECTION 3: EVALUATION
# =============================================================

def evaluate(model, X, Y, name="Model"):
    print(f"[EVAL] {name}")
    pred = model.predict(X)
    mse  = mean_squared_error(Y, pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(Y, pred)
    print("MSE :", mse)
    print("RMSE:", rmse)
    print("R2  :", r2)
    return pred, mse, rmse, r2


def compare(rf_rmse, lr_rmse, rf_r2, lr_r2):
    print("\n===== MODEL COMPARISON =====")
    print("Neural Net  RMSE:", rf_rmse)
    print("Linear Reg  RMSE:", lr_rmse)
    print("Neural Net  R2  :", rf_r2)
    print("Linear Reg  R2  :", lr_r2)


# =============================================================
# SECTION 4: VISUALIZATION  (academic white style)
# =============================================================

def plot_prediction(y_true, y_pred, title="Model", save_path=None):
    """Scatter plot of predicted vs actual values with identity line and metrics."""
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mae  = np.mean(np.abs(y_true - y_pred))

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(y_true, y_pred,
               c=C["blue"], alpha=0.35, s=18, linewidths=0, label="Samples")

    lo  = min(y_true.min(), y_pred.min())
    hi  = max(y_true.max(), y_pred.max())
    pad = (hi - lo) * 0.05
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad],
            color=C["red"], lw=1.2, ls="--", label="Ideal ($y=\\hat{y}$)")

    metrics_txt = (f"$R^2$  = {r2:.4f}\n"
                   f"RMSE = {rmse:.4f}\n"
                   f"MAE  = {mae:.4f}")
    ax.text(0.05, 0.95, metrics_txt,
            transform=ax.transAxes, fontsize=9, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="#cccccc", alpha=0.9))

    ax.set_xlabel("Actual Value")
    ax.set_ylabel("Predicted Value")
    ax.set_title(f"Predicted vs Actual - {title}")
    ax.legend(loc="lower right")
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path)
        print(f"[VIZ] Saved -> {save_path}")
    plt.show()
    return fig


def plot_residuals(y_true, y_pred, title="Model", save_path=None):
    """Two-panel residual analysis: scatter + histogram with normal fit."""
    y_true    = np.array(y_true).flatten()
    y_pred    = np.array(y_pred).flatten()
    residuals = y_true - y_pred

    fig = plt.figure(figsize=(10, 4.2))
    gs  = gridspec.GridSpec(1, 2, wspace=0.35)

    ax1 = fig.add_subplot(gs[0])
    ax1.axhline(0, color=C["red"], lw=1.2, ls="--", zorder=1)
    ax1.scatter(y_pred, residuals,
                c=C["blue"], alpha=0.35, s=16, linewidths=0, zorder=2)
    std = residuals.std()
    ax1.axhline( std, color=C["grey"], lw=0.8, ls=":", label=f"+/-1 SD ({std:.3f})")
    ax1.axhline(-std, color=C["grey"], lw=0.8, ls=":")
    ax1.fill_between([y_pred.min(), y_pred.max()], -std, std,
                     color=C["grey"], alpha=0.08)
    ax1.set_xlabel("Predicted Value")
    ax1.set_ylabel("Residual  ($y - \\hat{y}$)")
    ax1.set_title(f"Residuals vs Predicted - {title}")
    ax1.legend(fontsize=8)

    ax2 = fig.add_subplot(gs[1])
    n_bins = min(50, max(20, int(len(residuals) ** 0.5)))
    ax2.hist(residuals, bins=n_bins,
             color=C["blue"], alpha=0.7, edgecolor="white", linewidth=0.4)
    mu, sigma = residuals.mean(), residuals.std()
    x_range   = np.linspace(residuals.min(), residuals.max(), 300)
    pdf_vals  = sp_norm.pdf(x_range, mu, sigma)
    scale     = len(residuals) * (residuals.max() - residuals.min()) / n_bins
    ax2.plot(x_range, pdf_vals * scale, color=C["red"], lw=1.4,
             label=f"Normal fit\n$\\mu$={mu:.3f}, $\\sigma$={sigma:.3f}")
    ax2.axvline(0, color=C["dark"], lw=0.8, ls="--")
    ax2.set_xlabel("Residual")
    ax2.set_ylabel("Count")
    ax2.set_title("Residual Distribution")
    ax2.legend(fontsize=8)

    fig.suptitle(f"Residual Analysis - {title}", fontsize=13,
                 fontweight="bold", y=1.02)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path)
        print(f"[VIZ] Saved -> {save_path}")
    plt.show()
    return fig


def plot_loss_curve(loss_curve, title="Neural Network", save_path=None):
    """Training MSE per epoch with EMA smoothing and best-epoch marker."""
    losses = np.array(loss_curve.loss_curve
                      if hasattr(loss_curve, "loss_curve")
                      else loss_curve)

    if losses.ndim == 0 or len(losses) == 0:
        print("[VIZ] No loss data available.")
        return None

    epochs = np.arange(1, len(losses) + 1)

    def ema(x, alpha=0.15):
        s    = np.zeros_like(x)
        s[0] = x[0]
        for i in range(1, len(x)):
            s[i] = alpha * x[i] + (1 - alpha) * s[i - 1]
        return s

    smooth = ema(losses)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, losses, color=C["blue"], alpha=0.3, lw=0.9, label="Raw MSE")
    ax.plot(epochs, smooth, color=C["blue"], lw=2.0,            label="Smoothed (EMA)")

    best_ep  = int(np.argmin(losses)) + 1
    best_val = losses[best_ep - 1]
    ax.scatter([best_ep], [best_val], color=C["red"], zorder=5, s=60,
               label=f"Best: {best_val:.4f} (ep {best_ep})")
    ax.axvline(best_ep, color=C["red"], lw=0.8, ls="--", alpha=0.5)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Squared Error")
    ax.set_title(f"Training Loss Curve - {title}")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path)
        print(f"[VIZ] Saved -> {save_path}")
    plt.show()
    return fig


def plot_correlation(X, feature_names=None, save_path=None):
    """Annotated Pearson correlation heatmap (blue-white-red)."""
    X = np.array(X)
    n = X.shape[1]

    if feature_names is None:
        feature_names = [f"F{i+1}" for i in range(n)]

    corr = np.corrcoef(X.T)
    fig, ax = plt.subplots(figsize=(7, 6))
    cmap = plt.cm.RdBu_r
    im   = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1, aspect="auto")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson $r$", fontsize=10)
    cbar.ax.tick_params(labelsize=8)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(feature_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(feature_names, fontsize=9)

    for i in range(n):
        for j in range(n):
            val     = corr[i, j]
            txt_col = "white" if abs(val) > 0.6 else "black"
            ax.text(j, i, f"{val:.2f}",
                    ha="center", va="center", fontsize=7, color=txt_col)

    ax.set_title("Feature Correlation Matrix", pad=12)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path)
        print(f"[VIZ] Saved -> {save_path}")
    plt.show()
    return fig


def plot_all(model, X_te, Y_te,
             model_name="Model",
             feature_names=None,
             X_tr=None,
             save_dir=None):
    """Generate all four professional plots in one call."""
    def _path(name):
        if save_dir is None:
            return None
        os.makedirs(save_dir, exist_ok=True)
        return os.path.join(save_dir, name)

    y_pred = model.predict(X_te)
    X_corr = X_tr if X_tr is not None else X_te

    plot_prediction(Y_te, y_pred,
                    title=model_name,
                    save_path=_path(f"{model_name}_pred_vs_actual.png"))
    plot_residuals(Y_te, y_pred,
                   title=model_name,
                   save_path=_path(f"{model_name}_residuals.png"))

    if hasattr(model, "loss_curve") and len(model.loss_curve) > 0:
        plot_loss_curve(model,
                        title=model_name,
                        save_path=_path(f"{model_name}_loss_curve.png"))
    else:
        print("[VIZ] Skipping loss curve (not available for this model type)")

    plot_correlation(X_corr,
                     feature_names=feature_names,
                     save_path=_path("feature_correlation.png"))
    print("[VIZ] All plots generated.")


# Legacy aliases
def feature_importance(model):
    if not hasattr(model, "feature_importances_"):
        print("[VIZ] No feature importance available for this model type.")
        return
    imp = model.feature_importances_
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(range(len(imp)), imp, color=C["blue"], alpha=0.8)
    ax.set_xlabel("Feature Index")
    ax.set_ylabel("Importance")
    ax.set_title("Feature Importance")
    fig.tight_layout()
    plt.show()


def correlation(X):
    plot_correlation(X)


# =============================================================
# SECTION 5: UTILS
# =============================================================

def save_model(model, name="model.pkl"):
    joblib.dump(model, name)
    print("[UTIL] Model saved:", name)


def load_model(name="model.pkl"):
    print("[UTIL] Loading model:", name)
    return joblib.load(name)


# =============================================================
# SECTION 6: GUI  (enhanced style by Mingyang Xia & Suzi Wang)
# =============================================================

class WaterQualityGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Water Quality Prediction System")
        self.root.geometry("950x740")
        self.root.configure(bg='#f0f4f8')
        self.root.resizable(False, False)

        self.center_window()

        self.X_tr  = None
        self.X_te  = None
        self.Y_tr  = None
        self.Y_te  = None
        self.model = None
        self.pred  = None

        self.colors = {
            'bg'           : '#f0f4f8',
            'card'         : '#ffffff',
            'primary'      : '#2c7da0',
            'secondary'    : '#61a5c2',
            'accent'       : '#89c2d9',
            'text'         : '#2d3e50',
            'text_light'   : '#ffffff',
            'button'       : '#2c7da0',
            'button_hover' : '#1f5e7a',
            'success'      : '#2a9d8f',
            'warning'      : '#e9c46a',
        }

        self.setup_ui()

    def center_window(self):
        self.root.update_idletasks()
        w, h = 950, 740
        x = (self.root.winfo_screenwidth()  // 2) - (w // 2)
        y = (self.root.winfo_screenheight() // 2) - (h // 2)
        self.root.geometry(f'{w}x{h}+{x}+{y}')

    # ------------------------------------------------------------------ UI --
    def setup_ui(self):
        main_container = tk.Frame(self.root, bg=self.colors['bg'])
        main_container.pack(fill=tk.BOTH, expand=True)

        main_frame = tk.Frame(main_container, bg=self.colors['bg'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=30, pady=20)

        # ── Header ──
        header_frame = tk.Frame(main_frame, bg=self.colors['bg'])
        header_frame.pack(fill=tk.X, pady=(0, 12))

        tk.Label(
            header_frame,
            text="Water Quality ML System",
            font=font.Font(family="Segoe UI", size=22, weight="bold"),
            fg=self.colors['text'], bg=self.colors['bg']
        ).pack()

        tk.Label(
            header_frame,
            text="Created by: Mingyang Xia & Suzi Wang",
            font=font.Font(family="Segoe UI", size=11),
            fg='#6c757d', bg=self.colors['bg']
        ).pack(pady=(4, 0))

        tk.Frame(main_frame, height=2, bg=self.colors['primary']).pack(
            fill=tk.X, pady=(0, 14))

        # ── Section label: Pipeline ──
        tk.Label(
            main_frame, text="Pipeline",
            font=font.Font(family="Segoe UI", size=12, weight="bold"),
            fg=self.colors['primary'], bg=self.colors['bg']
        ).pack(anchor='w')

        # ── Row 1: Load / Train / Evaluate ──
        row1 = tk.Frame(main_frame, bg=self.colors['bg'])
        row1.pack(fill=tk.X, pady=(4, 0))
        for i in range(3):
            row1.columnconfigure(i, weight=1)

        self.create_card(
            row1,
            title="1. Data Loading",
            description="Load and preprocess the water quality dataset from file",
            button_text="Load Dataset",
            command=self.load_dataset,
            row=0, col=0
        )
        self.create_card(
            row1,
            title="2. Model Training",
            description="Train Neural Network regression model on prepared data",
            button_text="Train Model",
            command=self.train_model,
            row=0, col=1
        )
        self.create_card(
            row1,
            title="3. Evaluation",
            description="Calculate RMSE, MSE and R2 performance metrics",
            button_text="Evaluate Model",
            command=self.evaluate_model,
            row=0, col=2
        )

        # ── Section label: Visualizations ──
        tk.Label(
            main_frame, text="Visualizations",
            font=font.Font(family="Segoe UI", size=12, weight="bold"),
            fg=self.colors['primary'], bg=self.colors['bg']
        ).pack(anchor='w', pady=(14, 0))

        # ── Row 2: four plot cards ──
        row2 = tk.Frame(main_frame, bg=self.colors['bg'])
        row2.pack(fill=tk.X, pady=(4, 0))
        for i in range(4):
            row2.columnconfigure(i, weight=1)

        self.create_card(
            row2,
            title="Prediction Plot",
            description="Predicted vs actual scatter with R2 / RMSE / MAE",
            button_text="Show Plot",
            command=self.show_prediction_plot,
            row=0, col=0
        )
        self.create_card(
            row2,
            title="Residual Analysis",
            description="Residual scatter + distribution histogram with normal fit",
            button_text="Show Residuals",
            command=self.show_residual_plot,
            row=0, col=1
        )
        self.create_card(
            row2,
            title="Loss Curve",
            description="Training MSE per epoch with EMA smoothing and best-epoch marker",
            button_text="Show Loss Curve",
            command=self.show_loss_curve,
            row=0, col=2
        )
        self.create_card(
            row2,
            title="Correlation Heatmap",
            description="Annotated Pearson correlation matrix of input features",
            button_text="Show Correlation",
            command=self.show_correlation,
            row=0, col=3
        )

        # ── Show All Plots button ──
        all_btn_frame = tk.Frame(main_frame, bg=self.colors['bg'])
        all_btn_frame.pack(fill=tk.X, pady=(14, 0))

        all_btn = tk.Button(
            all_btn_frame,
            text="Show ALL Plots",
            command=self.show_all_plots,
            bg=self.colors['primary'],
            fg=self.colors['text_light'],
            font=font.Font(family="Segoe UI", size=11, weight="bold"),
            relief=tk.FLAT, bd=0,
            padx=35, pady=10,
            cursor='hand2'
        )
        all_btn.pack(anchor='center')

        def _all_enter(e): all_btn.configure(bg=self.colors['button_hover'])
        def _all_leave(e): all_btn.configure(bg=self.colors['button'])
        all_btn.bind("<Enter>", _all_enter)
        all_btn.bind("<Leave>", _all_leave)

        # ── Status bar ──
        result_frame = tk.Frame(
            main_frame, bg=self.colors['card'],
            highlightbackground=self.colors['primary'],
            highlightthickness=1
        )
        result_frame.pack(fill=tk.X, pady=(18, 0))

        tk.Label(result_frame, text="📊", font=("Segoe UI", 16),
                 bg=self.colors['card']).pack(side=tk.LEFT, padx=(20, 10), pady=15)

        self.result_label = tk.Label(
            result_frame,
            text="Ready | Please load dataset to begin",
            fg=self.colors['text'], bg=self.colors['card'],
            font=font.Font(family="Segoe UI", size=12, weight="bold")
        )
        self.result_label.pack(side=tk.LEFT, padx=5, pady=15)

        self.status_canvas = tk.Canvas(
            result_frame, width=14, height=14,
            bg=self.colors['card'], highlightthickness=0
        )
        self.status_canvas.pack(side=tk.RIGHT, padx=20)
        self.status_indicator = self.status_canvas.create_oval(
            2, 2, 12, 12, fill=self.colors['warning'], outline=""
        )

    def create_card(self, parent, title, description,
                    button_text, command, row, col):
        """Styled card with coloured left accent bar, placed via grid."""
        card = tk.Frame(
            parent, bg=self.colors['card'],
            highlightbackground='#e0e0e0', highlightthickness=1
        )
        card.grid(row=row, column=col, padx=8, pady=6, sticky='nsew')

        # Left accent bar
        tk.Frame(card, width=5, bg=self.colors['primary']).pack(
            side=tk.LEFT, fill=tk.Y)

        # Content
        content = tk.Frame(card, bg=self.colors['card'])
        content.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=12, pady=12)

        tk.Label(
            content, text=title,
            font=font.Font(family="Segoe UI", size=10, weight="bold"),
            fg=self.colors['primary'], bg=self.colors['card'], anchor='w'
        ).pack(anchor='w')

        tk.Label(
            content, text=description,
            font=font.Font(family="Segoe UI", size=8),
            fg='#6c757d', bg=self.colors['card'], anchor='w',
            wraplength=175, justify='left'
        ).pack(anchor='w', pady=(3, 10))

        btn = tk.Button(
            content, text=button_text, command=command,
            bg=self.colors['button'], fg=self.colors['text_light'],
            font=font.Font(family="Segoe UI", size=9, weight="bold"),
            relief=tk.FLAT, bd=0, padx=16, pady=5, cursor='hand2'
        )
        btn.pack(anchor='w')

        def on_enter(e): btn.configure(bg=self.colors['button_hover'])
        def on_leave(e): btn.configure(bg=self.colors['button'])
        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)

    def update_status(self, message, is_success=False, is_warning=False):
        self.result_label.config(text=message)
        if is_success:
            self.status_canvas.itemconfig(self.status_indicator,
                                          fill=self.colors['success'])
            self.root.after(
                2000,
                lambda: self.status_canvas.itemconfig(
                    self.status_indicator, fill=self.colors['primary'])
            )
        elif is_warning:
            self.status_canvas.itemconfig(self.status_indicator,
                                          fill=self.colors['warning'])
        else:
            self.status_canvas.itemconfig(self.status_indicator,
                                          fill=self.colors['primary'])

    # --------------------------------------------------------- Pipeline -----
    def load_dataset(self):
        try:
            self.X_tr, self.X_te, self.Y_tr, self.Y_te = load_data()
            self.X_tr, self.X_te = normalize(self.X_tr, self.X_te)
            self.update_status("Dataset loaded! Ready for training.", is_success=True)
            messagebox.showinfo("Success", "Dataset loaded and normalised!")
        except Exception as e:
            self.update_status(f"Failed to load: {str(e)[:60]}", is_warning=False)
            messagebox.showerror("Error", str(e))

    def train_model(self):
        if self.X_tr is None:
            self.update_status("Please load dataset first!", is_warning=True)
            messagebox.showwarning("Warning", "Load dataset first!")
            return
        self.model = train_rf(self.X_tr, self.Y_tr)
        self.update_status("Model trained! Ready for evaluation.", is_success=True)
        messagebox.showinfo("Success", "Neural Network model trained!")

    def evaluate_model(self):
        if self.model is None:
            self.update_status("Please train model first!", is_warning=True)
            messagebox.showwarning("Warning", "Train model first!")
            return
        pred, mse, rmse, r2 = evaluate(
            self.model, self.X_te, self.Y_te, "Neural Net")
        self.pred = pred
        result_text = f"RMSE: {rmse:.6f}  |  MSE: {mse:.6f}  |  R2: {r2:.6f}"
        self.update_status(result_text, is_success=True)
        messagebox.showinfo(
            "Evaluation Results",
            f"Model Performance:\n\n"
            f"  RMSE: {rmse:.6f}\n"
            f"  MSE:  {mse:.6f}\n"
            f"  R2:   {r2:.6f}"
        )

    # --------------------------------------------------------- Plots --------
    def _check_evaluated(self):
        if self.pred is None:
            self.update_status("Please evaluate model first!", is_warning=True)
            messagebox.showwarning("Warning", "Run evaluation first!")
            return False
        return True

    def show_prediction_plot(self):
        if not self._check_evaluated():
            return
        plot_prediction(self.Y_te, self.pred, title="NeuralNet")
        self.update_status("Prediction plot displayed.", is_success=True)

    def show_residual_plot(self):
        if not self._check_evaluated():
            return
        plot_residuals(self.Y_te, self.pred, title="NeuralNet")
        self.update_status("Residual analysis displayed.", is_success=True)

    def show_loss_curve(self):
        if self.model is None:
            self.update_status("Please train model first!", is_warning=True)
            messagebox.showwarning("Warning", "Train model first!")
            return
        if not (hasattr(self.model, "loss_curve") and
                len(self.model.loss_curve) > 0):
            messagebox.showinfo("Info",
                                "No loss curve data available for this model.")
            return
        plot_loss_curve(self.model, title="NeuralNet")
        self.update_status("Loss curve displayed.", is_success=True)

    def show_correlation(self):
        if self.X_tr is None:
            self.update_status("Please load dataset first!", is_warning=True)
            messagebox.showwarning("Warning", "Load dataset first!")
            return
        plot_correlation(self.X_tr)
        self.update_status("Correlation heatmap displayed.", is_success=True)

    def show_all_plots(self):
        if not self._check_evaluated():
            return
        plot_all(self.model, self.X_te, self.Y_te,
                 model_name="NeuralNet",
                 X_tr=self.X_tr)
        self.update_status("All plots displayed.", is_success=True)


# =============================================================
# SECTION 7: MAIN ENTRY POINT
# =============================================================

def run_gui():
    """Launch the GUI."""
    try:
        root.destroy()          # type: ignore
    except Exception:
        pass
    root = tk.Tk()
    root.lift()
    root.attributes("-topmost", True)
    root.after(500, lambda: root.attributes("-topmost", False))
    try:
        root.iconbitmap('icon.ico')
    except Exception:
        pass
    app = WaterQualityGUI(root)
    root.update()
    root.after(100, lambda: app.update_status(
        "Ready | Please load dataset to begin", is_success=False))
    try:
        root.mainloop()
    except KeyboardInterrupt:
        root.destroy()


def run_pipeline():
    """Run the full training + evaluation pipeline (no GUI)."""
    print("========== WATER QUALITY PROJECT ==========")

    X_tr, X_te, Y_tr, Y_te = load_data()
    check_missing(X_tr, Y_tr)
    X_tr, X_te = normalize(X_tr, X_te)

    rf = train_rf(X_tr, Y_tr)
    lr = train_lr(X_tr, Y_tr)

    rf_pred, _, rf_rmse, rf_r2 = evaluate(rf, X_te, Y_te, "Neural Net")
    lr_pred, _, lr_rmse, lr_r2 = evaluate(lr, X_te, Y_te, "Linear Regression")

    plot_all(rf, X_te, Y_te,
             model_name="NeuralNet",
             X_tr=X_tr,
             save_dir="figures")

    plot_prediction(Y_te, lr_pred, title="Linear Regression")
    plot_residuals(Y_te,  lr_pred, title="Linear Regression")

    save_model(rf, "rf_model.pkl")
    compare(rf_rmse, lr_rmse, rf_r2, lr_r2)

    print("\nDONE")


if __name__ == "__main__":
    # Change to run_pipeline() to run the CLI pipeline instead of the GUI
    run_gui()