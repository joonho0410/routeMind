"""1단계 · CFLP 결과를 folium 지도로 그린다.

- 열린 허브: 큰 원 + 이름·가동률 라벨. 허브마다 색이 하나로 고정된다 (시나리오가 바뀌어도 같은 색)
- 닫힌 허브: 회색 빈 원 + 이름
- 고객: 배정된 허브 색의 작은 점 (크기는 수요량에 비례, 냉장 고객은 검은 테두리), 허브까지 가는 얇은 선
- 냉장 허브(❄)는 라벨에 표시

색만으로 구분하지 않도록 고객→허브 선과 허브 라벨을 함께 그린다.
"""

from __future__ import annotations

import math

import folium
import pandas as pd

# 범주형 팔레트 (dataviz 기본 팔레트 순서). 산점도에서는 앞 3색이 서로 잘 구분된다
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CLOSED_COLOR = "#9c9c9c"
TEXT = "#191919"


def hub_colors(hub_ids: list[str]) -> dict[str, str]:
    """허브 id 목록에 팔레트 색을 순서대로 고정 배정한다. 여러 시나리오의 열린 허브 합집합을 넘기면 된다."""
    if len(hub_ids) > len(PALETTE):
        raise ValueError(f"색을 줄 허브가 {len(hub_ids)}개로 팔레트 {len(PALETTE)}색보다 많다")
    return dict(zip(hub_ids, PALETTE))


def _label(text: str, lat: float, lon: float, bold: bool) -> folium.Marker:
    weight = 700 if bold else 400
    html = (f'<div style="font: {weight} 12px sans-serif; color: {TEXT}; white-space: nowrap; '
            f'background: rgba(255,255,255,.85); padding: 1px 4px; border-radius: 3px; '
            f'transform: translate(10px, -50%); display: inline-block">{text}</div>')
    return folium.Marker([lat, lon], icon=folium.DivIcon(html=html, icon_size=(0, 0), icon_anchor=(0, 0)))


def make_map(
    customers: pd.DataFrame,
    hubs: pd.DataFrame,
    result: dict,
    colors: dict[str, str] | None = None,
    title: str = "",
) -> folium.Map:
    """run_scenario 결과(result)를 지도로 만든다. customers·hubs는 data/generated의 표 그대로."""
    if result["opened"] is None:
        raise ValueError(f"해가 없는 결과는 그릴 수 없다 (status={result['status']})")
    colors = colors or hub_colors(result["opened"])
    hub = hubs.set_index("hub_id")
    cust = customers.set_index("customer_id")

    m = folium.Map(
        location=[customers["lat"].mean(), customers["lon"].mean()],
        zoom_start=11,
        tiles="Esri.WorldGrayCanvas",  # API 키 없이 쓰는 회색 배경 지도 (CartoDB는 키 필요)
        control_scale=True,
    )

    # 고객 → 허브 선 (가장 아래 층)
    lines = folium.FeatureGroup(name="배정 선")
    for i, j in result["assign"].items():
        folium.PolyLine(
            [(cust.at[i, "lat"], cust.at[i, "lon"]), (hub.at[j, "lat"], hub.at[j, "lon"])],
            color=colors[j], weight=1, opacity=0.35,
        ).add_to(lines)
    lines.add_to(m)

    # 고객 점: 면적이 수요량에 비례하도록 반지름 ∝ √수요
    pts = folium.FeatureGroup(name="고객")
    for i, j in result["assign"].items():
        row = cust.loc[i]
        folium.CircleMarker(
            [row["lat"], row["lon"]],
            radius=1.5 + 0.5 * math.sqrt(row["demand_kg"]),
            # 냉장 고객은 검은 테두리, 상온 고객은 흰 테두리 (겹치는 점 사이 간격 역할)
            color=TEXT if row["product_type"] == "chilled" else "#ffffff", weight=1,
            fill=True, fill_color=colors[j], fill_opacity=0.9,
            tooltip=f"{i} · {row['district']} · {row['demand_kg']}kg · {row['product_type']} → {j}",
        ).add_to(pts)
    pts.add_to(m)

    # 허브 (가장 위 층)
    for j, row in hub.iterrows():
        cold = " ❄" if row["has_cold"] else ""
        if j in result["opened"]:
            folium.CircleMarker(
                [row["lat"], row["lon"]], radius=11,
                color=TEXT, weight=2, fill=True, fill_color=colors[j], fill_opacity=1,
                tooltip=f"{j} {row['name']}{cold} · 적재 {result['load_kg'][j]:,.0f}/{row['capacity_kg']:,}kg",
            ).add_to(m)
            _label(f"{j} {row['name']}{cold} · {result['utilization'][j]:.0%}", row["lat"], row["lon"], True).add_to(m)
        else:
            folium.CircleMarker(
                [row["lat"], row["lon"]], radius=7,
                color=CLOSED_COLOR, weight=2, fill=True, fill_color="#ffffff", fill_opacity=1,
                tooltip=f"{j} {row['name']}{cold} (닫힘)",
            ).add_to(m)
            _label(f"{j} {row['name']}{cold}", row["lat"], row["lon"], False).add_to(m)

    if title:
        box = (f'<div style="position: fixed; top: 12px; left: 56px; z-index: 1000; background: #fff; '
               f'padding: 8px 12px; border-radius: 6px; box-shadow: 0 1px 4px rgba(0,0,0,.2); '
               f'font: 13px/1.5 sans-serif; color: {TEXT}">{title}<br>'
               f'<span style="color: #666">점 = 고객 (크기 ∝ 수요, 검은 테두리 = 냉장) · '
               f'큰 원 = 연 허브 (% = 가동률) · 빈 원 = 닫힌 허브 · ❄ = 냉장 허브</span></div>')
        m.get_root().html.add_child(folium.Element(box))
    return m
