import pandas as pd
import pytest

from data.generate import Config, generate
from optimizer.location.cflp import build_sets, load_sets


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

