import pandera as pa
import pytest

from src.make_dataset import make_dataset
from src.validate_data import schema


def test_valid_data_passes():

    df = make_dataset(n=100)

    schema.validate(df)


def test_age_out_of_range_fails():

    df = make_dataset(n=100)

    df.loc[0, "age"] = 150

    with pytest.raises(pa.errors.SchemaError):
        schema.validate(df)


def test_missing_column_fails():

    df = make_dataset(n=100)

    df = df.drop(columns=["churn"])

    with pytest.raises(pa.errors.SchemaError):
        schema.validate(df)