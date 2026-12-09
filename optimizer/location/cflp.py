"""1단계 · 용량제약 시설입지 문제(CFLP).

데이터 준비(집합·파라미터)와 PuLP 모델 생성. 수식은 README '문제 정의서' 참고.

냉장 제약 x_ij = 0 (i ∈ I^cold, j ∉ J^cold)을 제약식으로 넣는 대신, 처음부터
배정 가능한 (고객, 허브) 쌍만 변수로 만든다. 그러면 변수 수가 줄고(5,000 → 4,355),
모델의 다른 제약은 이 쌍들 위에서만 쓰면 된다.

실행 (저장소 루트에서):
    uv run python -m optimizer.location.cflp
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pulp

DATA_DIR = Path("data/generated")
CSV_ENCODING = "utf-8-sig"


@dataclass(frozen=True)
class CFLPSets:
    hubs: list[str]  # J: 후보 허브 id
    customers: list[str]  # I: 고객 id
    allowed: list[tuple[str, str]]  # (i, j): 고객 i를 허브 j에 배정할 수 있는 쌍 → x_ij 변수를 만들 쌍
    hubs_of: dict[str, list[str]]  # i → 고객 i가 배정될 수 있는 허브들 (배정 제약 Σ_j x_ij = 1 에 사용)
    customers_of: dict[str, list[str]]  # j → 허브 j에 배정될 수 있는 고객들 (용량 제약 Σ_i d_i x_ij ≤ Q_j y_j 에 사용)


def build_sets(customers: pd.DataFrame, hubs: pd.DataFrame) -> CFLPSets:
    """고객·허브 표에서 CFLP 집합을 만든다. 냉장 고객 × 비냉장 허브 쌍은 뺀다."""
    hub_ids = hubs["hub_id"].tolist()
    customer_ids = customers["customer_id"].tolist()

    cold_hubs = set(hubs.loc[hubs["has_cold"], "hub_id"])
    chilled_customers = set(customers.loc[customers["product_type"] == "chilled", "customer_id"])

    allowed = [
        (i, j)
        for i in customer_ids
        for j in hub_ids
        if not (i in chilled_customers and j not in cold_hubs)
    ]

    # allowed를 고객 기준, 허브 기준으로 다시 묶은 색인. 순서는 csv 순서를 따른다.
    hubs_of: dict[str, list[str]] = {i: [] for i in customer_ids}
    customers_of: dict[str, list[str]] = {j: [] for j in hub_ids}
    for i, j in allowed:
        hubs_of[i].append(j)
        customers_of[j].append(i)

    return CFLPSets(hub_ids, customer_ids, allowed, hubs_of, customers_of)


@dataclass(frozen=True)
class CFLPParams:
    fixed_cost: dict[str, float]  # f_j: 허브 고정비 (원/일)
    capacity: dict[str, float]  # Q_j: 허브 처리 용량 (kg/일)
    demand: dict[str, float]  # d_i: 고객 수요 (kg)
    dist: dict[tuple[str, str], float]  # ℓ_ij: 허브–고객 거리 (km). allowed 쌍만 담는다


def build_params(customers: pd.DataFrame, hubs: pd.DataFrame, dist_km: pd.DataFrame, sets: CFLPSets) -> CFLPParams:
    """표에서 파라미터 사전을 만든다. dist_km은 행·열 이름이 node_id인 거리 행렬."""
    return CFLPParams(
        fixed_cost=dict(zip(hubs["hub_id"], hubs["fixed_cost_krw"])),
        capacity=dict(zip(hubs["hub_id"], hubs["capacity_kg"])),
        demand=dict(zip(customers["customer_id"], customers["demand_kg"])),
        dist={(i, j): float(dist_km.at[i, j]) for i, j in sets.allowed},
    )


def _read_tables(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    customers = pd.read_csv(data_dir / "customers.csv", encoding=CSV_ENCODING)
    hubs = pd.read_csv(data_dir / "hubs.csv", encoding=CSV_ENCODING)
    return customers, hubs


def load_sets(data_dir: Path = DATA_DIR) -> CFLPSets:
    """data/generated/의 CSV를 읽어 CFLP 집합을 만든다."""
    return build_sets(*_read_tables(data_dir))


def load_data(data_dir: Path = DATA_DIR) -> tuple[CFLPSets, CFLPParams]:
    """data/generated/의 CSV를 읽어 집합과 파라미터를 함께 만든다."""
    customers, hubs = _read_tables(data_dir)
    dist_km = pd.read_csv(data_dir / "distance_km.csv", encoding=CSV_ENCODING, index_col=0)
    sets = build_sets(customers, hubs)
    return sets, build_params(customers, hubs, dist_km, sets)


# ---------------------------------------------------------------- 모델


@dataclass(frozen=True)
class CFLPModel:
    prob: pulp.LpProblem
    y: dict[str, pulp.LpVariable]  # y_j: 허브 j를 열면 1
    x: dict[tuple[str, str], pulp.LpVariable]  # x_ij: 고객 i를 허브 j에 배정하면 1 (allowed 쌍만)


def build_model(sets: CFLPSets, params: CFLPParams, alpha: float, linking: bool = True) -> CFLPModel:
    """CFLP MIP를 만든다. 풀지는 않는다.

    alpha:   수송 단가 (원/kg·km). 시나리오마다 바꾸는 값이라 기본값을 두지 않는다.
    linking: True면 x_ij ≤ y_j를 모든 allowed 쌍에 넣는다 (강한 정식화).
             False면 빼고, 용량 제약만 x와 y를 잇는다 (약한 정식화). README 실험용 스위치.
    """
    f, Q, d, dist = params.fixed_cost, params.capacity, params.demand, params.dist
    prob = pulp.LpProblem("CFLP", pulp.LpMinimize)

    # 결정변수. 냉장 고객 × 비냉장 허브 쌍은 처음부터 만들지 않는다.
    # (PuLP 4부터 변수는 LpVariable(...)이 아니라 문제 객체의 add_variable로 만든다)
    y = {j: prob.add_variable(f"y_{j}", cat=pulp.LpBinary) for j in sets.hubs}
    x = {(i, j): prob.add_variable(f"x_{i}_{j}", cat=pulp.LpBinary) for i, j in sets.allowed}

    # 목적함수: Σ_j f_j y_j + Σ_(i,j) α d_i ℓ_ij x_ij
    fixed = pulp.lpSum(f[j] * y[j] for j in sets.hubs)
    transport = pulp.lpSum(alpha * d[i] * dist[i, j] * x[i, j] for i, j in sets.allowed)
    prob += fixed + transport, "total_cost"

    # 배정 제약: 모든 고객은 배정 가능한 허브 중 정확히 하나에
    for i in sets.customers:
        prob += pulp.lpSum(x[i, j] for j in sets.hubs_of[i]) == 1, f"assign_{i}"

    # 용량 제약: 허브가 닫혀 있으면(y_j = 0) 아무도 못 받고, 열려 있으면 Q_j까지
    for j in sets.hubs:
        prob += pulp.lpSum(d[i] * x[i, j] for i in sets.customers_of[j]) <= Q[j] * y[j], f"capacity_{j}"

    # 연결 제약: 용량 제약에 이미 함의되지만 LP 완화를 강하게 만든다
    if linking:
        for i, j in sets.allowed:
            prob += x[i, j] <= y[j], f"link_{i}_{j}"

    return CFLPModel(prob, y, x)


# ---------------------------------------------------------------- 풀이


def run_scenario(
    sets: CFLPSets,
    params: CFLPParams,
    alpha: float,
    linking: bool = True,
    time_limit: float = 600.0,
    closed: Iterable[str] = (),
) -> dict:
    """모델을 만들어 풀고, 시나리오 비교에 필요한 값을 사전으로 돌려준다.

    closed: 강제로 닫을 허브 (y_j = 0). "이 허브를 못 쓰면 비용이 얼마나 오르나" 분석용.

    비용은 솔버 목적함수 값을 그대로 쓰지 않고 해(y, x)에서 다시 계산한다.
    그래야 고정비 + 수송비 = 총비용이 정확히 맞고, 두 항을 따로 비교할 수 있다.
    해가 없으면(Infeasible 등) 해에서 나오는 값은 모두 None이다.
    """
    m = build_model(sets, params, alpha=alpha, linking=linking)
    prob = m.prob  # CFLPModel은 frozen이라 m.prob += ... 처럼 속성에 다시 대입할 수 없다
    for j in closed:
        prob += m.y[j] == 0, f"closed_{j}"
    st = m.prob.solve(pulp.HiGHS(gapRel=0, msg=False, timeLimit=time_limit))

    result: dict = {
        "status": st.status.name,  # Optimal이 아니어도 TimeLimit이면 해는 있을 수 있다
        "alpha": alpha,
        "time_s": st.time,
        "opened": None,
        "n_opened": None,
        "assign": None,
        "fixed_cost": None,
        "transport_cost": None,
        "total_cost": None,
        "gap": None,
        "load_kg": None,
        "utilization": None,
    }
    if not st.has_solution:
        return result

    opened = [j for j in sets.hubs if m.y[j].value() > 0.5]
    assign = {i: j for (i, j), var in m.x.items() if var.value() > 0.5}  # 고객 → 허브 (folium 지도에 사용)

    load = {j: 0.0 for j in opened}
    for i, j in assign.items():
        load[j] += params.demand[i]

    fixed = sum(params.fixed_cost[j] for j in opened)
    transport = sum(alpha * params.demand[i] * params.dist[i, j] for i, j in assign.items())
    total = fixed + transport

    result.update(
        opened=opened,
        n_opened=len(opened),
        assign=assign,
        fixed_cost=fixed,
        transport_cost=transport,
        total_cost=total,
        # 최적이면 0. 부동소수점 오차로 -1e-16 같은 값이 나와 0으로 자른다
        gap=max(0.0, (st.objective - st.best_bound) / abs(st.objective)),
        load_kg=load,
        utilization={j: load[j] / params.capacity[j] for j in opened},
    )
    return result


if __name__ == "__main__":
    sets, params = load_data()
    print(f"허브 {len(sets.hubs)} · 고객 {len(sets.customers)} · 배정 가능 쌍 {len(sets.allowed):,}")
    for linking in (True, False):
        m = build_model(sets, params, alpha=50.0, linking=linking)  # alpha는 임시값, 시나리오 분석에서 정한다
        print(f"linking={linking}: 변수 {m.prob.numVariables():,} · 제약 {m.prob.numConstraints():,}")
