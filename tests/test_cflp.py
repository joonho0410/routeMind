import itertools

import pandas as pd
import pulp
import pytest

from data.generate import Config, generate
from optimizer.location.cflp import CFLPParams, build_model, build_sets, load_sets, run_scenario


@pytest.fixture
def toy():
    # 허브 2곳(H1만 냉장), 고객 3곳(C2만 냉장)
    hubs = pd.DataFrame({"hub_id": ["H1", "H2"], "has_cold": [True, False]})
    customers = pd.DataFrame({"customer_id": ["C1", "C2", "C3"], "product_type": ["ambient", "chilled", "ambient"]})
    return build_sets(customers, hubs)


def test_chilled_customer_only_goes_to_cold_hub(toy):
    assert toy.hubs_of["C2"] == ["H1"]
    assert ("C2", "H2") not in toy.allowed
    assert len(toy.allowed) == 3 * 2 - 1


def test_indexes_match_allowed(toy):
    assert toy.hubs_of == {"C1": ["H1", "H2"], "C2": ["H1"], "C3": ["H1", "H2"]}
    assert toy.customers_of == {"H1": ["C1", "C2", "C3"], "H2": ["C1", "C3"]}


def test_seed42_data_has_4355_allowed_pairs(tmp_path):
    generate(Config(seed=42), tmp_path)
    s = load_sets(tmp_path)
    # 500×10 - 냉장 고객 129 × 비냉장 허브 5 = 4,355
    assert len(s.hubs) == 10 and len(s.customers) == 500
    assert len(s.allowed) == 4355
    assert sum(len(v) for v in s.hubs_of.values()) == len(s.allowed)
    assert sum(len(v) for v in s.customers_of.values()) == len(s.allowed)
    assert all(s.hubs_of[i] for i in s.customers)  # 배정할 허브가 없는 고객은 없다


# ------------------------------------------------------------- 모델


@pytest.fixture
def toy_params(toy):
    # H1(냉장)은 비싸고 작으며, H2는 싸지만 냉장 고객을 못 받는다.
    # H1 용량 25kg이면 C2(냉장, 10kg) 외에 고객 하나만 더 받을 수 있다.
    return CFLPParams(
        fixed_cost={"H1": 100.0, "H2": 30.0},
        capacity={"H1": 25.0, "H2": 100.0},
        demand={"C1": 10.0, "C2": 10.0, "C3": 10.0},
        dist={("C1", "H1"): 1.0, ("C1", "H2"): 5.0, ("C2", "H1"): 2.0, ("C3", "H1"): 1.0, ("C3", "H2"): 1.0},
    )


def _brute_force(sets, params, alpha):
    """가능한 배정을 전부 나열해 최소 비용을 구한다 (작은 예제 검증용)."""
    best = float("inf")
    for choice in itertools.product(*(sets.hubs_of[i] for i in sets.customers)):
        load = {j: 0.0 for j in sets.hubs}
        for i, j in zip(sets.customers, choice):
            load[j] += params.demand[i]
        if any(load[j] > params.capacity[j] for j in sets.hubs):
            continue
        cost = sum(params.fixed_cost[j] for j in set(choice))
        cost += sum(alpha * params.demand[i] * params.dist[i, j] for i, j in zip(sets.customers, choice))
        best = min(best, cost)
    return best


def test_model_size_with_and_without_linking(toy, toy_params):
    strong = build_model(toy, toy_params, alpha=1.0, linking=True)
    weak = build_model(toy, toy_params, alpha=1.0, linking=False)
    assert strong.prob.numVariables() == weak.prob.numVariables() == 2 + 5  # y 2개 + x 5개
    assert strong.prob.numConstraints() == 3 + 2 + 5  # 배정 + 용량 + 연결
    assert weak.prob.numConstraints() == 3 + 2


@pytest.mark.parametrize("linking", [True, False])
@pytest.mark.parametrize("alpha", [0.1, 1.0, 10.0])
def test_toy_optimum_matches_brute_force(toy, toy_params, linking, alpha):
    m = build_model(toy, toy_params, alpha=alpha, linking=linking)
    st = m.prob.solve(pulp.HiGHS(msg=False))
    assert st.status == pulp.LpSolveStatus.Optimal
    assert st.objective == pytest.approx(_brute_force(toy, toy_params, alpha))
    assert m.x["C2", "H1"].value() == pytest.approx(1.0)  # 냉장 고객은 냉장 허브로


# ------------------------------------------------------------- 시나리오


@pytest.mark.parametrize("alpha", [0.1, 1.0, 10.0])
def test_run_scenario_cost_breakdown(toy, toy_params, alpha):
    r = run_scenario(toy, toy_params, alpha=alpha)
    assert r["status"] == "Optimal"
    assert r["fixed_cost"] + r["transport_cost"] == r["total_cost"]
    assert r["total_cost"] == pytest.approx(_brute_force(toy, toy_params, alpha), abs=1)
    assert r["fixed_cost"] == sum(toy_params.fixed_cost[j] for j in r["opened"])
    assert "H1" in r["opened"] and r["n_opened"] == len(r["opened"])  # 냉장 고객 때문에 H1은 반드시 연다
    assert sum(r["load_kg"].values()) == pytest.approx(sum(toy_params.demand.values()))
    assert all(0 < u <= 1 for u in r["utilization"].values())


def test_run_scenario_reports_infeasible(toy, toy_params):
    tiny = CFLPParams(**{**toy_params.__dict__, "capacity": {"H1": 1.0, "H2": 1.0}})
    r = run_scenario(toy, tiny, alpha=1.0)
    assert r["status"] != "Optimal"
    assert r["opened"] is None and r["total_cost"] is None


def test_run_scenario_closed_hub(toy, toy_params):
    # H2를 닫으면 H1 하나로 30kg를 받아야 하는데 용량이 25kg라 불가능
    assert run_scenario(toy, toy_params, alpha=1.0, closed=["H2"])["status"] == "Infeasible"
    # H1 용량을 늘리면 H1 하나만 열고 모두 H1로
    big = CFLPParams(**{**toy_params.__dict__, "capacity": {"H1": 100.0, "H2": 100.0}})
    r = run_scenario(toy, big, alpha=1.0, closed=["H2"])
    assert r["opened"] == ["H1"] and set(r["assign"].values()) == {"H1"}
