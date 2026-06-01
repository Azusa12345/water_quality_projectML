from data_processing import load_data, check_missing, normalize
from models import train_rf, train_lr
from evaluation import evaluate, compare
from visualization import plot_prediction, feature_importance, correlation
from utils import save_model


if __name__ == "__main__":

    print("========== WATER QUALITY PROJECT ==========")

    # 1. Load data
    X_tr, X_te, Y_tr, Y_te = load_data()

    # 2. Check data
    check_missing(X_tr, Y_tr)

    # 3. Normalize
    X_tr, X_te = normalize(X_tr, X_te)

    # 4. Train models
    rf = train_rf(X_tr, Y_tr)
    lr = train_lr(X_tr, Y_tr)

    # 5. Evaluate
    rf_pred, _, rf_rmse, rf_r2 = evaluate(rf, X_te, Y_te, "Random Forest")
    lr_pred, _, lr_rmse, lr_r2 = evaluate(lr, X_te, Y_te, "Linear Regression")

    # 6. Visualization
    plot_prediction(Y_te, rf_pred, "Random Forest")
    plot_prediction(Y_te, lr_pred, "Linear Regression")

    feature_importance(rf)
    correlation(X_tr)

    # 7. Save model
    save_model(rf, "rf_model.pkl")

    # 8. Compare
    compare(rf_rmse, lr_rmse, rf_r2, lr_r2)

    print("\nDONE")