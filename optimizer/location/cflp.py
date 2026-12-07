"""1단계 · 용량제약 시설입지 문제(CFLP).

지금은 모델에 넣을 집합을 만드는 데이터 준비 부분만 있다. 수식은 README '문제 정의서' 참고.

냉장 제약 x_ij = 0 (i ∈ I^cold, j ∉ J^cold)을 제약식으로 넣는 대신, 처음부터
배정 가능한 (고객, 허브) 쌍만 변수로 만든다. 그러면 변수 수가 줄고(5,000 → 4,355),
모델의 다른 제약은 이 쌍들 위에서만 쓰면 된다.

실행 (저장소 루트에서):
    uv run python -m optimizer.location.cflp
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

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


def load_sets(data_dir: Path = DATA_DIR) -> CFLPSets:
    """data/generated/의 CSV를 읽어 CFLP 집합을 만든다."""
    customers = pd.read_csv(data_dir / "customers.csv", encoding=CSV_ENCODING)
    hubs = pd.read_csv(data_dir / "hubs.csv", encoding=CSV_ENCODING)
    return build_sets(customers, hubs)


if __name__ == "__main__":
    s = load_sets()
    print(f"허브 {len(s.hubs)} · 고객 {len(s.customers)} · 배정 가능 쌍 {len(s.allowed):,}")
    print("허브별 배정 가능 고객 수:", {j: len(c) for j, c in s.customers_of.items()})
