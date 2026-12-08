"""1단계 실험 · CFLP 시나리오 분석.

시나리오마다 run_scenario로 풀고, 어떤 허브를 열었는지·비용이 어떻게 나뉘는지를
experiments/results.csv에 한 줄씩 추가한다. 지금은 기준(base) 시나리오만 있다.

실행 (저장소 루트에서, data/generated/가 있어야 함):
    uv run python -m experiments.cflp_scenarios              # 기본: alpha 50
    uv run python -m experiments.cflp_scenarios --alpha 20
"""

from __future__ import annotations

import argparse
import json
from datetime import date

import highspy

from experiments.cflp_linking import append_rows
from optimizer.location.cflp import DATA_DIR, load_data, run_scenario


def to_row(scenario: str, instance: str, seed: int, r: dict) -> dict:
    """run_scenario 결과를 결과표 한 줄로 바꾼다. 비용 분해와 허브별 가동률은 note에 넣는다."""
    if r["opened"] is None:
        note = f"scenario={scenario}, alpha={r['alpha']:g}, {r['status']}, 해 없음"
        return {"date": date.today().isoformat(), "algorithm": "CFLP-MIP", "instance": instance, "seed": seed,
                "objective": "", "lp_relaxation": "", "gap": "", "time_s": round(r["time_s"], 3), "note": note}
    util = " ".join(f"{j}:{u:.0%}" for j, u in r["utilization"].items())
    note = (f"scenario={scenario}, alpha={r['alpha']:g}, gapRel=0, HiGHS {highspy.Highs().version()}, {r['status']}, "
            f"fixed={r['fixed_cost']:,.0f}, transport={r['transport_cost']:,.0f}, "
            f"open={'+'.join(r['opened'])}, util={util}")
    return {
        "date": date.today().isoformat(),
        "algorithm": "CFLP-MIP",
        "instance": instance,
        "seed": seed,
        "objective": round(r["total_cost"], 1),
        "lp_relaxation": "",  # 시나리오 분석에서는 LP 완화를 따로 풀지 않는다 (cflp_linking.py 참고)
        "gap": round(r["gap"], 6),
        "time_s": round(r["time_s"], 3),
        "note": note,
    }


def print_summary(scenario: str, r: dict) -> None:
    print(f"[{scenario}] {r['status']} · {r['time_s']:.2f}s")
    if r["opened"] is None:
        return
    print(f"  총비용 {r['total_cost']:>13,.0f}원 = 고정비 {r['fixed_cost']:,.0f} + 수송비 {r['transport_cost']:,.0f}")
    for j in r["opened"]:
        print(f"  {j}: {r['load_kg'][j]:>7,.0f} kg  가동률 {r['utilization'][j]:.0%}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="CFLP 시나리오 분석")
    p.add_argument("--alpha", type=float, default=50.0, help="수송 단가 원/kg·km (기본 50)")
    p.add_argument("--time-limit", type=float, default=600.0, help="MIP 1회 시간 제한(초)")
    a = p.parse_args(argv)

    meta = json.loads((DATA_DIR / "metadata.json").read_text(encoding="utf-8"))
    seed, s = meta["config"]["seed"], meta["summary"]
    instance = f"seoul-{s['n_customers']}c-{s['n_hubs']}h"
    sets, params = load_data()

    r = run_scenario(sets, params, alpha=a.alpha, time_limit=a.time_limit)
    print_summary("base", r)
    append_rows([to_row("base", instance, seed, r)])
    print("→ experiments/results.csv에 1줄 추가")


if __name__ == "__main__":
    main()
