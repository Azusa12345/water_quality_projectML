# -*- coding: utf-8 -*-
"""
Created on Mon May 11 13:11:27 2026

@author: Zixin
"""

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score


def evaluate(model, X, Y, name="Model"):

    print(f"[EVAL] {name}")

    pred = model.predict(X)

    mse = mean_squared_error(Y, pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(Y, pred)

    print("MSE :", mse)
    print("RMSE:", rmse)
    print("R2  :", r2)

    return pred, mse, rmse, r2


def compare(rf_rmse, lr_rmse, rf_r2, lr_r2):

    print("\n===== MODEL COMPARISON =====")

    print("Random Forest RMSE:", rf_rmse)
    print("Linear Regression RMSE:", lr_rmse)

    print("Random Forest R2:", rf_r2)
    print("Linear Regression R2:", lr_r2)