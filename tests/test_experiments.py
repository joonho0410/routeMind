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
