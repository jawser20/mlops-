import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import prepare_data  # noqa: E402


def test_prepare_data():
    x_train, x_test, y_train, y_test = prepare_data("Churn_Modelling.csv")
    assert len(x_train) > 0
    assert len(x_train) == len(y_train)
