import matplotlib.pyplot as plt
import numpy as np

def plot_prediction(y_true, y_pred, title):
    # 兼容 1D 和 2D 数组
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    plt.figure()
    plt.scatter(y_true, y_pred, alpha=0.3)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(title)
    plt.show()

def feature_importance(model):
    if not hasattr(model, "feature_importances_"):
        print("[VIZ] No feature importance available")
        return
    imp = model.feature_importances_
    plt.figure()
    plt.bar(range(len(imp)), imp)
    plt.title("Feature Importance")
    plt.show()

def correlation(X):
    corr = np.corrcoef(np.array(X).T)
    plt.figure()
    plt.imshow(corr)
    plt.title("Feature Correlation")
    plt.colorbar()
    plt.show()