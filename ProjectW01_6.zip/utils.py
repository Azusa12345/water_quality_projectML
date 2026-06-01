# -*- coding: utf-8 -*-
"""
Created on Wed May  6 13:31:16 2026

@author: Zixin
"""

import joblib


def save_model(model, name="model.pkl"):

    joblib.dump(model, name)

    print("[UTIL] Model saved:", name)


def load_model(name="model.pkl"):

    print("[UTIL] Loading model:", name)

    return joblib.load(name)