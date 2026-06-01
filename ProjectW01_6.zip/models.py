import numpy as np

# =============================================================
# Handwritten Neural Network (2 hidden layers, ReLU, MSE loss)
# Architecture: input(11) -> 64 -> 32 -> 1
# Trained with mini-batch SGD + momentum
# =============================================================

class NeuralNetRegressor:
    """
    Fully hand-written neural network for regression.
    No sklearn / torch / tensorflow used.

    Architecture
    ------------
    Layer 1 : Linear(n_input -> h1)  + ReLU
    Layer 2 : Linear(h1     -> h2)  + ReLU
    Output  : Linear(h2     -> 1)   (no activation)

    Training
    --------
    Loss      : Mean Squared Error (MSE)
    Optimizer : Mini-batch SGD with momentum
    """

    def __init__(self,
                 hidden1=64,
                 hidden2=32,
                 lr=0.01,
                 epochs=100,
                 batch_size=256,
                 momentum=0.9,
                 random_state=42):
        self.hidden1     = hidden1
        self.hidden2     = hidden2
        self.lr          = lr
        self.epochs      = epochs
        self.batch_size  = batch_size
        self.momentum    = momentum
        self.random_state = random_state
        self.weights     = {}   # W1, b1, W2, b2, W3, b3
        self.loss_curve  = []   # MSE per epoch (for optional plotting)

    # ----------------------------------------------------------
    # Activation functions
    # ----------------------------------------------------------
    def _relu(self, Z):
        return np.maximum(0, Z)

    def _relu_deriv(self, Z):
        return (Z > 0).astype(np.float64)

    # ----------------------------------------------------------
    # Weight initialisation (He initialisation for ReLU)
    # ----------------------------------------------------------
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
        # Momentum velocity terms (same shape as weights)
        self.velocity = {k: np.zeros_like(v) for k, v in self.weights.items()}

    # ----------------------------------------------------------
    # Forward pass  ->  returns cache for backprop
    # ----------------------------------------------------------
    def _forward(self, X):
        W1, b1 = self.weights["W1"], self.weights["b1"]
        W2, b2 = self.weights["W2"], self.weights["b2"]
        W3, b3 = self.weights["W3"], self.weights["b3"]

        Z1 = X  @ W1 + b1          # (batch, h1)
        A1 = self._relu(Z1)

        Z2 = A1 @ W2 + b2          # (batch, h2)
        A2 = self._relu(Z2)

        Z3 = A2 @ W3 + b3          # (batch, 1)
        # Linear output for regression

        cache = {"X": X, "Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2, "Z3": Z3}
        return Z3, cache

    # ----------------------------------------------------------
    # Backward pass  ->  returns gradients dict
    # ----------------------------------------------------------
    def _backward(self, Z3, Y_batch, cache):
        m = Y_batch.shape[0]
        X, Z1, A1, Z2, A2 = cache["X"], cache["Z1"], cache["A1"], cache["Z2"], cache["A2"]

        # Output layer gradient  (dL/dZ3 = 2/m * (Z3 - Y))
        dZ3 = (2.0 / m) * (Z3 - Y_batch)               # (batch, 1)

        dW3 = A2.T @ dZ3                                # (h2, 1)
        db3 = dZ3.sum(axis=0, keepdims=True)            # (1, 1)

        # Hidden layer 2
        dA2 = dZ3 @ self.weights["W3"].T                # (batch, h2)
        dZ2 = dA2 * self._relu_deriv(Z2)               # (batch, h2)

        dW2 = A1.T @ dZ2                                # (h1, h2)
        db2 = dZ2.sum(axis=0, keepdims=True)            # (1, h2)

        # Hidden layer 1
        dA1 = dZ2 @ self.weights["W2"].T                # (batch, h1)
        dZ1 = dA1 * self._relu_deriv(Z1)               # (batch, h1)

        dW1 = X.T @ dZ1                                 # (n_input, h1)
        db1 = dZ1.sum(axis=0, keepdims=True)            # (1, h1)

        return {"W1": dW1, "b1": db1,
                "W2": dW2, "b2": db2,
                "W3": dW3, "b3": db3}

    # ----------------------------------------------------------
    # SGD + momentum update
    # ----------------------------------------------------------
    def _update(self, grads):
        for key in self.weights:
            self.velocity[key] = (self.momentum * self.velocity[key]
                                  - self.lr * grads[key])
            self.weights[key] += self.velocity[key]

    # ----------------------------------------------------------
    # Public API: fit
    # ----------------------------------------------------------
    def fit(self, X, Y):
        X = np.array(X, dtype=np.float64)
        Y = np.array(Y, dtype=np.float64).reshape(-1, 1)
        n_samples, n_input = X.shape

        self._init_weights(n_input)
        self.loss_curve = []

        for epoch in range(self.epochs):
            # Shuffle data each epoch
            idx = np.random.default_rng(epoch).permutation(n_samples)
            X_s, Y_s = X[idx], Y[idx]

            epoch_loss = 0.0
            n_batches  = 0

            for start in range(0, n_samples, self.batch_size):
                X_b = X_s[start: start + self.batch_size]
                Y_b = Y_s[start: start + self.batch_size]

                Z3, cache = self._forward(X_b)
                grads     = self._backward(Z3, Y_b, cache)
                self._update(grads)

                batch_loss = np.mean((Z3 - Y_b) ** 2)
                epoch_loss += batch_loss
                n_batches  += 1

            avg_loss = epoch_loss / n_batches
            self.loss_curve.append(avg_loss)

            if (epoch + 1) % 10 == 0:
                print(f"[NN] Epoch {epoch+1:>3}/{self.epochs}  MSE={avg_loss:.6f}")

        print("[NN] Training complete")
        return self

    # ----------------------------------------------------------
    # Public API: predict
    # ----------------------------------------------------------
    def predict(self, X):
        X = np.array(X, dtype=np.float64)
        Z3, _ = self._forward(X)
        return Z3.flatten()


# =============================================================
# Wrapper functions (keep same interface as before)
# =============================================================

def train_nn(X, Y,
             hidden1=64, hidden2=32,
             lr=0.01, epochs=100,
             batch_size=256):
    """Train and return a NeuralNetRegressor."""
    print("[MODEL] Training Neural Network...")
    model = NeuralNetRegressor(
        hidden1=hidden1,
        hidden2=hidden2,
        lr=lr,
        epochs=epochs,
        batch_size=batch_size,
    )
    model.fit(X, Y)
    print("[MODEL] NN training done")
    return model


def train_rf(X, Y):
    return train_nn(X, Y, hidden1=128, hidden2=64, lr=0.005, epochs=200, batch_size=256)


def train_lr(X, Y):
    """Hand-written Linear Regression via Normal Equation (no sklearn)."""
    print("[MODEL] Training Linear Regression (Normal Equation)...")
    X = np.array(X, dtype=np.float64)
    Y = np.array(Y, dtype=np.float64).ravel()

    # Add bias column
    X_b = np.hstack([np.ones((X.shape[0], 1)), X])

    # theta = (X^T X)^{-1} X^T Y
    theta = np.linalg.lstsq(X_b, Y, rcond=None)[0]

    class LRModel:
        def __init__(self, theta):
            self.theta = theta
        def predict(self, X):
            X = np.array(X, dtype=np.float64)
            X_b = np.hstack([np.ones((X.shape[0], 1)), X])
            return X_b @ self.theta

    print("[MODEL] LR training done")
    return LRModel(theta)