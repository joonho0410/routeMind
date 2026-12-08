import pandas as pd

from experiments.cflp_linking import COLUMNS, append_rows


def test_append_rows_writes_header_once_and_one_bom(tmp_path):
    path = tmp_path / "results.csv"
    row = {c: "" for c in COLUMNS} | {"algorithm": "테스트", "objective": 1.5}
    append_rows([row], path)
    append_rows([row, row], path)

    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf") and raw.count(b"\xef\xbb\xbf") == 1  # BOM은 맨 앞에 한 번만
    df = pd.read_csv(path, encoding="utf-8-sig")
    assert list(df.columns) == COLUMNS
    assert len(df) == 3 and (df["algorithm"] == "테스트").all()


def test_scenario_row_has_table_columns():
    from experiments.cflp_scenarios import to_row

    solved = {"status": "Optimal", "alpha": 50.0, "time_s": 1.23456, "opened": ["H01", "H03"],
              "fixed_cost": 100.0, "transport_cost": 23.45, "total_cost": 123.45, "gap": 0.0,
              "utilization": {"H01": 0.5, "H03": 0.9}}
    row = to_row("base", "toy", 42, solved)
    assert list(row) == COLUMNS
    assert row["objective"] == 123.5 and "open=H01+H03" in row["note"] and "H03:90%" in row["note"]

    none = {"status": "Infeasible", "alpha": 50.0, "time_s": 0.01, "opened": None}
    row = to_row("base", "toy", 42, none)
    assert list(row) == COLUMNS and row["objective"] == "" and "Infeasible" in row["note"]
