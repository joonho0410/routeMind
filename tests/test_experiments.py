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


def test_scale_demand_and_not_nearest():
    from experiments.cflp_scenarios import not_nearest, scale_demand
    from optimizer.location.cflp import CFLPParams

    params = CFLPParams(fixed_cost={}, capacity={}, demand={"C1": 10.0, "C2": 5.0}, dist={})
    assert scale_demand(params, 1.2).demand == {"C1": 12.0, "C2": 6.0}
    assert params.demand == {"C1": 10.0, "C2": 5.0}  # 원본은 그대로

    dist = pd.DataFrame({"H1": [1.0, 1.0], "H2": [5.0, 9.0], "H3": [0.5, 9.0]}, index=["C1", "C2"])
    r = {"opened": ["H1", "H2"], "assign": {"C1": "H2", "C2": "H1"}}  # C1은 H1이 더 가까운데 H2로 (H3는 닫힘)
    assert not_nearest(r, dist) == ["C1"]
