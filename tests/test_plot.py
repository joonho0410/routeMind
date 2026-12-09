import json

import pandas as pd
import pytest

from optimizer.location.cflp import CFLPParams, build_sets, run_scenario
from optimizer.location.plot import PALETTE, hub_colors, make_map


@pytest.fixture
def toy_tables():
    hubs = pd.DataFrame({
        "hub_id": ["H1", "H2"], "name": ["냉장", "상온"], "lat": [37.50, 37.55], "lon": [127.00, 127.05],
        "capacity_kg": [100, 100], "has_cold": [True, False],
    })
    customers = pd.DataFrame({
        "customer_id": ["C1", "C2", "C3"], "district": ["강남구"] * 3, "lat": [37.51, 37.52, 37.54],
        "lon": [127.01, 127.02, 127.04], "product_type": ["ambient", "chilled", "ambient"], "demand_kg": [10.0] * 3,
    })
    return customers, hubs


def _solve(customers, hubs, f2=30.0):
    sets = build_sets(customers, hubs)
    params = CFLPParams(
        fixed_cost={"H1": 100.0, "H2": f2},
        capacity={"H1": 100.0, "H2": 100.0},
        demand=dict(zip(customers["customer_id"], customers["demand_kg"])),
        dist={(i, j): 1.0 for i, j in sets.allowed},
    )
    return run_scenario(sets, params, alpha=1.0)


def test_make_map_draws_hubs_and_title(toy_tables, tmp_path):
    customers, hubs = toy_tables
    r = _solve(customers, hubs, f2=1000.0)  # H2가 비싸서 H1 하나만 연다
    assert r["opened"] == ["H1"]
    out = tmp_path / "m.html"
    make_map(customers, hubs, r, title="테스트 지도").save(out)
    html = out.read_text(encoding="utf-8")
    assert "테스트 지도" in html
    assert "H2 상온 (닫힘)" in html  # 툴팁은 그대로 들어간다
    # 허브 라벨(DivIcon)은 JSON 문자열로 들어가 한글이 \uXXXX로 이스케이프된다. 가동률 30/100 = 30%
    assert json.dumps("H1 냉장 ❄ · 30%")[1:-1] in html


def test_make_map_rejects_result_without_solution(toy_tables):
    customers, hubs = toy_tables
    with pytest.raises(ValueError):
        make_map(customers, hubs, {"opened": None, "status": "Infeasible"})


def test_hub_colors_fixed_order_and_limit():
    assert hub_colors(["H07", "H03"]) == {"H07": PALETTE[0], "H03": PALETTE[1]}
    with pytest.raises(ValueError):
        hub_colors([f"H{k}" for k in range(len(PALETTE) + 1)])
