"""Loading spreadsheets and describing them to the model. No LLM, no network."""
import os
import tempfile

import pandas as pd

from tabular import TableStore, safe_identifier

DATA = os.path.join(os.path.dirname(__file__), "data")


def test_sample_csv_is_loaded_as_a_table():
    store = TableStore(DATA)
    assert store.available and "sample_forecast" in store.tables
    assert len(store.tables["sample_forecast"]) == 720


def test_schema_lists_real_values_but_no_rows():
    schema = TableStore(DATA).schema_text()
    assert "AMAZON" in schema and "RED LABEL" in schema           # allowed values
    assert '"Sales_offtake_eaches/offtake_forecast_eaches"' in schema
    assert "202506" in schema                                      # months listed as values
    assert "73.78" not in schema                                   # no data rows leak


def test_column_overview_is_names_only():
    overview = TableStore(DATA).column_overview()
    assert "sample_forecast:" in overview and "AMAZON" not in overview


def test_table_names_become_safe_sql_identifiers():
    assert safe_identifier("plan 2025:Sheet1") == "plan_2025_Sheet1"
    assert safe_identifier("2025 plan") == "t_2025_plan"
    assert safe_identifier("a;DROP TABLE x") == "a_DROP_TABLE_x"


def test_excel_files_and_duplicate_names():
    with tempfile.TemporaryDirectory() as folder:
        frame = pd.DataFrame({"BM": [202506], "units": [10]})
        frame.to_excel(os.path.join(folder, "plan.xlsx"), index=False)
        os.makedirs(os.path.join(folder, "sub"))
        frame.to_csv(os.path.join(folder, "sub", "plan.csv"), index=False)
        assert sorted(TableStore(folder).tables) == ["plan", "plan_2"]


def test_empty_or_missing_folder_is_not_an_error():
    assert not TableStore("/definitely/not/here").available
    with tempfile.TemporaryDirectory() as folder:
        assert not TableStore(folder).available
