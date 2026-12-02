import os


def test_model_file_exists():
    assert os.path.exists("model.joblib") or os.path.exists("classifier.joblib")
