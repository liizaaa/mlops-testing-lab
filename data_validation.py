"""Валидация данных для лабораторной работы № 7."""

import pandas as pd
import pandera as pa
from pandera import Check, Column

FEATURES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

iris_schema = pa.DataFrameSchema(
    {
        "sepal length (cm)": Column(float, Check.ge(0.0), nullable=False),
        "sepal width (cm)": Column(float, Check.ge(0.0), nullable=False),
        "petal length (cm)": Column(float, Check.ge(0.0), nullable=False),
        "petal width (cm)": Column(float, Check.ge(0.0), nullable=False),
    },
    strict=True,
    coerce=True,
)


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Проверяет набор данных по схеме Pandera."""
    return iris_schema.validate(df)


def validate_with_great_expectations(df: pd.DataFrame) -> bool:
    """
    Выполняет проверки Great Expectations.

    Используется API PandasDataset из версии GE 0.15.x,
    совместимый с учебным примером из методички.
    """
    import great_expectations as ge

    ge_df = ge.from_pandas(df)
    results = [
        ge_df.expect_column_to_exist("sepal length (cm)"),
        ge_df.expect_column_values_to_not_be_null("petal length (cm)"),
        ge_df.expect_column_values_to_be_between(
            "petal width (cm)", min_value=0.0, max_value=10.0
        ),
    ]
    return all(result["success"] for result in results)
