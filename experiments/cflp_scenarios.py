"""1단계 실험 · CFLP 시나리오 분석.

시나리오 3개를 풀어 비교한다.
- base:        data/generated 그대로
- demand-up20: 모든 고객 수요 × 1.2
- chilled40:   같은 시드로 냉장 고객 비율만 25% → 40%로 바꿔 데이터를 다시 생성.
               생성기는 비율과 상관없이 난수를 같은 순서로 뽑으므로 위치·수요는 base와 같고
               상품 유형만 달라진다

그리고 base에서 연 허브를 하나씩 강제로 닫아 다시 푼다 ("이 허브를 못 쓰면 비용이 얼마나 오르나").

결과
- experiments/results.csv에 풀이마다 한 줄씩 추가
- 화면에 README용 마크다운 비교표 출력
- docs/maps/cflp_<시나리오>.html (folium 지도)과 .png (Chrome headless 캡처, Chrome이 있을 때만)

실행 (저장소 루트에서, data/generated/가 있어야 함):
    uv run python -m experiments.cflp_scenarios              # 기본: alpha 50
    uv run python -m experiments.cflp_scenarios --no-map     # 지도 생략
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import highspy
import pandas as pd

from data.generate import Config, generate
from experiments.cflp_linking import append_rows
from optimizer.location.cflp import CSV_ENCODING, DATA_DIR, CFLPParams, load_data, run_scenario
from optimizer.location.plot import hub_colors, make_map

MAP_DIR = Path("docs/maps")
CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


@dataclass(frozen=True)
class Scenario:
    name: str
    label: str  # 비교표·지도에 쓰는 한국어 설명
    demand_scale: float = 1.0
    chilled_share: float | None = None  # None이면 data/generated를 그대로 쓴다


SCENARIOS = [
    Scenario("base", "기준"),
    Scenario("demand-up20", "수요 +20%", demand_scale=1.2),
    Scenario("chilled40", "냉장 비율 40%", chilled_share=0.40),
]


def scale_demand(params: CFLPParams, k: float) -> CFLPParams:
    return dataclasses.replace(params, demand={i: d * k for i, d in params.demand.items()})


def scenario_data_dir(sc: Scenario, meta: dict, tmp: Path) -> Path:
    """시나리오가 읽을 데이터 폴더. 냉장 비율을 바꾸면 base와 같은 설정·시드로 tmp에 다시 생성한다."""
    if sc.chilled_share is None:
        return DATA_DIR
    out = tmp / sc.name
    generate(Config(**{**meta["config"], "chilled_share": sc.chilled_share}), out)
    return out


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


def avg_km_per_kg(r: dict, params: CFLPParams) -> float:
    """수요 가중 평균 수송 거리 Σ d_i ℓ_ij / Σ d_i (km). 수송비 ÷ (α × 총수요)와 같다."""
    return r["transport_cost"] / (r["alpha"] * sum(params.demand.values()))


def not_nearest(r: dict, dist_km: pd.DataFrame) -> list[str]:
    """열린 허브 중 직선거리로 가장 가까운 허브가 아닌 곳에 배정된 고객.

    냉장 조건(비냉장 허브는 냉장 고객을 못 받음)과 용량 때문에 생긴다. 이 수가 클수록
    "가까운 허브로 보낸다"는 직관과 최적해가 어긋나는 정도가 크다.
    """
    nearest = dist_km.loc[list(r["assign"]), r["opened"]].idxmin(axis=1)
    return [i for i, j in r["assign"].items() if nearest[i] != j]


def markdown_table(rows: list[tuple[str, dict, CFLPParams, float, pd.DataFrame]], base_total: float) -> str:
    """README에 붙일 비교표. rows = (표시 이름, run_scenario 결과, 파라미터, 냉장 수요 kg, 거리 행렬)."""
    head = ("| 시나리오 | 총수요 (냉장) kg | 개설 허브 | 총비용 (원/일) | 고정비 | 수송비 | "
            "평균 수송 거리 | 허브 가동률 | 최근접 허브가 아닌 배정 | 기준 대비 |\n"
            "|---|---|---|---|---|---|---|---|---|---|")
    lines = [head]
    for label, r, params, chilled_kg, dist_km in rows:
        if r["opened"] is None:
            lines.append(f"| {label} | | 해 없음 ({r['status']}) | | | | | | | |")
            continue
        far = not_nearest(r, dist_km)
        util = ", ".join(f"{j} {u:.0%}" for j, u in r["utilization"].items())
        diff = r["total_cost"] / base_total - 1
        lines.append(
            f"| {label} | {sum(params.demand.values()):,.0f} ({chilled_kg:,.0f}) | {' + '.join(r['opened'])} | "
            f"{r['total_cost']:,.0f} | {r['fixed_cost']:,.0f} | {r['transport_cost']:,.0f} | "
            f"{avg_km_per_kg(r, params):.2f} km | {util} | "
            f"{len(far)}곳 ({sum(params.demand[i] for i in far):,.0f} kg) | {diff:+.1%} |"
        )
    return "\n".join(lines)


def screenshot(html: Path, png: Path) -> bool:
    """Chrome headless로 지도 HTML을 PNG로 캡처한다. 타일을 받아야 하므로 인터넷이 필요하다."""
    chrome = CHROME if CHROME.exists() else shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        return False
    subprocess.run(
        [str(chrome), "--headless=new", "--disable-gpu", "--hide-scrollbars", "--window-size=1100,900",
         "--virtual-time-budget=15000", f"--screenshot={png.resolve()}", html.resolve().as_uri()],
        check=True, capture_output=True, timeout=120,
    )
    return png.exists()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="CFLP 시나리오 분석")
    p.add_argument("--alpha", type=float, default=50.0, help="수송 단가 원/kg·km (기본 50)")
    p.add_argument("--time-limit", type=float, default=600.0, help="MIP 1회 시간 제한(초)")
    p.add_argument("--no-map", action="store_true", help="지도 HTML·PNG를 만들지 않는다")
    a = p.parse_args(argv)

    meta = json.loads((DATA_DIR / "metadata.json").read_text(encoding="utf-8"))
    seed, s = meta["config"]["seed"], meta["summary"]
    instance = f"seoul-{s['n_customers']}c-{s['n_hubs']}h"

    log_rows, table_rows, solved = [], [], []
    base_total = float("nan")
    with tempfile.TemporaryDirectory() as tmp:
        for sc in SCENARIOS:
            data_dir = scenario_data_dir(sc, meta, Path(tmp))
            sets, params = load_data(data_dir)
            params = scale_demand(params, sc.demand_scale)
            customers = pd.read_csv(data_dir / "customers.csv", encoding=CSV_ENCODING)
            hubs = pd.read_csv(data_dir / "hubs.csv", encoding=CSV_ENCODING)
            dist_km = pd.read_csv(data_dir / "distance_km.csv", encoding=CSV_ENCODING, index_col=0)
            chilled_kg = sc.demand_scale * customers.loc[customers["product_type"] == "chilled", "demand_kg"].sum()

            r = run_scenario(sets, params, alpha=a.alpha, time_limit=a.time_limit)
            print(f"[{sc.name}] {r['status']} {r['time_s']:.2f}s open={r['opened']} total={r['total_cost'] or 0:,.0f}")
            log_rows.append(to_row(sc.name, instance, seed, r))
            table_rows.append((sc.label, r, params, chilled_kg, dist_km))
            solved.append((sc, r, customers, hubs))

            # 기준 시나리오에서만: 연 허브를 하나씩 닫아 다시 푼다
            if sc.name == "base" and r["opened"]:
                base_total = r["total_cost"]
                for j in r["opened"]:
                    rj = run_scenario(sets, params, alpha=a.alpha, time_limit=a.time_limit, closed=[j])
                    print(f"  [{j} 닫음] {rj['status']} open={rj['opened']} total={rj['total_cost'] or 0:,.0f}")
                    log_rows.append(to_row(f"base-close-{j}", instance, seed, rj))
                    table_rows.append((f"기준, {j} 사용 불가", rj, params, chilled_kg, dist_km))

    append_rows(log_rows)
    print(f"→ experiments/results.csv에 {len(log_rows)}줄 추가\n")
    print(markdown_table(table_rows, base_total))

    if a.no_map:
        return
    # 색은 허브에 고정: 기준 시나리오에서 연 허브부터, 다른 시나리오에서 새로 연 허브를 뒤에 붙여 순서대로 배정
    opened_any = list(dict.fromkeys(j for _, r, _, _ in solved if r["opened"] for j in r["opened"]))
    colors = hub_colors(opened_any)
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    for sc, r, customers, hubs in solved:
        if r["opened"] is None:
            continue
        title = (f"<b>CFLP · {sc.label}</b> (α={a.alpha:g}원/kg·km)<br>"
                 f"총비용 {r['total_cost']:,.0f}원/일 = 고정비 {r['fixed_cost']:,.0f} + 수송비 {r['transport_cost']:,.0f}")
        html = MAP_DIR / f"cflp_{sc.name}.html"
        make_map(customers, hubs, r, colors=colors, title=title).save(html)
        png = html.with_suffix(".png")
        print(f"지도 → {html}" + (f", {png}" if screenshot(html, png) else " (PNG 캡처 생략: Chrome 없음)"))


if __name__ == "__main__":
    main()
