import pandas as pd
import numpy as np

from src.monitor.psi import numerical_psi, categorical_psi


def test_no_drift():
    data = pd.Series(np.linspace(0, 1, 1000))

    assert numerical_psi(data, data) < 0.001


def test_numerical_drift():
    reference = pd.Series(np.linspace(0, 1, 1000))
    current = reference + 10

    assert numerical_psi(reference, current) >= 0.25


def test_categorical_drift():
    reference = pd.Series(["A", "A", "B"])
    current = pd.Series(["B", "B", "B"])

    assert categorical_psi(reference, current) >= 0.25