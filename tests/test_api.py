
import pandas as pd


def test_model_prediction(small_model):

    client = pd.DataFrame([{
        "age": 25,
        "gender": "M",
        "tenure": 12,
        "monthly_charges": 50
    }])

    prediction = small_model.predict(client)

    assert prediction.shape == (1,)
    assert prediction[0] in [0, 1]
