import os
import numpy as np
import scipy.io
from sklearn.preprocessing import StandardScaler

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

    # X_tr: (1, 423) cell array, each element is (37, 11)
    # -> stack into (423*37, 11) = (15651, 11)
    def unpack_X(arr):
        pieces = [arr[0, i] for i in range(arr.shape[1])]
        return np.vstack(pieces).astype(np.float64)

    # Y_tr: (37, 423) float array
    # -> transpose to (423, 37), then flatten to (15651,) by repeating per day
    def unpack_Y(arr):
        # arr shape: (37, 423) -> (423, 37) -> flatten row by row -> (15651,)
        return arr.T.flatten().astype(np.float64)

    X_tr = unpack_X(data["X_tr"])   # (15651, 11)
    X_te = unpack_X(data["X_te"])   # (10434, 11)
    Y_tr = unpack_Y(data["Y_tr"])   # (15651,)
    Y_te = unpack_Y(data["Y_te"])   # (10434,)

    print("[DATA] Final shapes:")
    print("X_tr:", X_tr.shape)
    print("Y_tr:", Y_tr.shape)
    print("X_te:", X_te.shape)
    print("Y_te:", Y_te.shape)

    return X_tr, X_te, Y_tr, Y_te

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