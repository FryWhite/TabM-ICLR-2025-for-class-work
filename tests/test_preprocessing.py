import numpy as np
import pandas as pd

from tabm_course.preprocessing import build_preprocessor


def test_preprocessor_fits_training_data_and_transforms_unseen_category() -> None:
    train = pd.DataFrame({"age": [20.0, np.nan, 40.0], "job": ["a", "b", "a"]})
    validation = pd.DataFrame({"age": [30.0], "job": ["unseen"]})
    preprocessor = build_preprocessor(train)
    train_array = preprocessor.fit_transform(train)
    validation_array = preprocessor.transform(validation)
    assert train_array.shape[0] == 3
    assert validation_array.shape == (1, train_array.shape[1])
    assert np.isfinite(validation_array).all()
