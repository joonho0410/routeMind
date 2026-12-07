"""1단계 실험 · 연결 제약 x_ij ≤ y_j가 있을 때와 없을 때 비교.

README 문제 정의서의 질문: "x_ij ≤ y_j를 빼고 풀면 LP 완화값과 풀이 시간이 어떻게 달라지는가?"

매 실행마다 모델을 새로 만들고 LP 완화 → MIP(gapRel=0) 순서로 푼 뒤,
experiments/results.csv에 한 줄씩 추가한다. 같은 시드면 목적함수 값은 매번 같고,
반복하는 이유는 실행 시간의 흔들림을 보기 위해서다.

실행 (저장소 루트에서, data/generated/가 있어야 함):
    uv run python -m experiments.cflp_linking              # 기본: alpha 50, 3회
    uv run python -m experiments.cflp_linking --runs 5 --alpha 20
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import date
from pathlib import Path

import highspy
import pulp

from optimizer.location.cflp import DATA_DIR, build_model, load_data

RESULTS = Path("experiments/results.csv")
COLUMNS = ["date", "algorithm", "instance", "seed", "objective", "lp_relaxation", "gap", "time_s", "note"]


def append_rows(rows: list[dict], path: Path = RESULTS) -> None:
    """결과표에 행을 추가한다. 파일이 없으면 머리글부터 쓴다."""
    is_new = not path.exists()
    # BOM은 파일 맨 앞에 한 번만: 새 파일이면 utf-8-sig, 이어 쓸 때는 utf-8
    with path.open("a", newline="", encoding="utf-8-sig" if is_new else "utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if is_new:
            w.writeheader()
        w.writerows(rows)


def run_once(sets, params, alpha: float, linking: bool, time_limit: float) -> dict:
    m = build_model(sets, params, alpha=alpha, linking=linking)
    lp = m.prob.solve(pulp.HiGHS(mip=False, msg=False))  # 이진 조건을 0 ≤ x, y ≤ 1로 푼 LP 완화
    mip = m.prob.solve(pulp.HiGHS(gapRel=0, msg=False, timeLimit=time_limit))
    # 솔버가 끝날 때의 MIP gap. 최적이면 0인데 부동소수점 오차로 -1e-16 같은 값이 나와 0으로 자른다
    gap = max(0.0, (mip.objective - mip.best_bound) / abs(mip.objective))
    return {
        "status": mip.status.name,
        "objective": round(mip.objective, 1),
        "lp_relaxation": round(lp.objective, 1),
        "gap": round(gap, 6),
        "time_s": round(mip.time, 3),
        "opened": [j for j in sets.hubs if m.y[j].value() > 0.5],
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="CFLP 연결 제약 유무 비교 실험")
    p.add_argument("--runs", type=int, default=3, help="정식화마다 반복 횟수 (기본 3)")
    p.add_argument("--alpha", type=float, default=50.0, help="수송 단가 원/kg·km (기본 50, 임시값)")
    p.add_argument("--time-limit", type=float, default=600.0, help="MIP 1회 시간 제한(초)")
    a = p.parse_args(argv)

    meta = json.loads((DATA_DIR / "metadata.json").read_text(encoding="utf-8"))
    seed, s = meta["config"]["seed"], meta["summary"]
    instance = f"seoul-{s['n_customers']}c-{s['n_hubs']}h"
    sets, params = load_data()

    rows = []
    for linking in (True, False):
        for k in range(1, a.runs + 1):
            r = run_once(sets, params, a.alpha, linking, a.time_limit)
            print(f"linking={linking!s:5} run {k}: {r['status']} obj={r['objective']:,.1f} "
                  f"LP={r['lp_relaxation']:,.1f} gap={r['gap']} {r['time_s']:.2f}s open={r['opened']}")
            rows.append({
                "date": date.today().isoformat(),
                "algorithm": f"CFLP-MIP linking={linking}",
                "instance": instance,
                "seed": seed,
                "objective": r["objective"],
                "lp_relaxation": r["lp_relaxation"],
                "gap": r["gap"],
                "time_s": r["time_s"],
                "note": f"alpha={a.alpha:g}, gapRel=0, HiGHS {highspy.Highs().version()}, "
                        f"{r['status']}, run {k}/{a.runs}, open={'+'.join(r['opened'])}",
            })
    append_rows(rows)
    print(f"→ {RESULTS}에 {len(rows)}줄 추가")


if __name__ == "__main__":
    main()
