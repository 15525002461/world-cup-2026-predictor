"""
2026 World Cup Predictor - 实时比分 (B 部分)
来源: ESPN API (https://site.api.espn.com/apis/site/v2/sports/soccer/fifa.world)
- /scoreboard 拿赛程+结果
- 缓存到 results_cache.json
- 动态更新 Elo
"""
import json
import os
import re
import urllib.request
from datetime import datetime
from typing import Dict, List, Optional

from data import ALL_TEAMS, INIT_ELO, ESPN_TO_INTERNAL

CACHE_FILE = os.path.join(os.path.dirname(__file__), "results_cache.json")
ESPN_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/fifa.world/scoreboard"


# ============================================================
# ESPN fetcher
# ============================================================
def fetch_from_espn(dates: str = "20260611-20260628") -> List[Dict]:
    """
    拉 ESPN scoreboard, 解析小组赛 (72 场) 全部结构
    dates: YYYYMMDD-YYYYMMDD
    """
    url = f"{ESPN_URL}?dates={dates}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read().decode("utf-8"))
    except Exception as e:
        print(f"⚠️ ESPN API 拉取失败: {e}, 降级用本地缓存")
        return []

    events = data.get("events", [])
    matches = []
    for e in events:
        comp = e["competitions"][0]
        note = comp.get("altGameNote", "")
        grp_m = re.search(r"Group ([A-L])", note)
        if not grp_m or "2nd Place" in note:
            continue  # 跳过 32 强虚拟场
        grp = grp_m.group(1)
        competitors = comp["competitors"]
        home = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
        away = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])
        # ESPN 队名 → 内部名
        h_team = ESPN_TO_INTERNAL.get(home["team"]["displayName"], home["team"]["displayName"])
        a_team = ESPN_TO_INTERNAL.get(away["team"]["displayName"], away["team"]["displayName"])

        status_obj = comp["status"]["type"]
        completed = status_obj.get("completed", False)
        # status: 1=scheduled, 2=in progress, 3=final
        state = status_obj.get("state", "pre")  # pre/in/post

        # 统一 score 字段为 int (ESPN 可能返回字符串或 null)
        def _safe_int(v):
            try:
                return int(v) if v is not None else None
            except (TypeError, ValueError):
                return None

        matches.append({
            "event_id": e["id"],
            "date": e["date"][:10],
            "group": grp,
            "team_a": h_team,  # 内部名 (主队)
            "team_b": a_team,  # 内部名 (客队)
            "home_away": "home",  # 主客标记
            "score_a": _safe_int(home.get("score")),
            "score_b": _safe_int(away.get("score")),
            "status": "finished" if completed else state,
            "stage": "group",
        })
    return matches


# ============================================================
# 缓存管理
# ============================================================
def load_cache() -> List[Dict]:
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return []


def save_cache(matches: List[Dict]):
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(matches, f, ensure_ascii=False, indent=2)


def load_results() -> Dict[str, Dict]:
    """
    加载已开赛结果 (用 event_id 作 key, 兼容旧 results dict 格式)
    API 内部用 List[Dict], 此处转 dict 兼容
    """
    matches = fetch_live_results()
    return {m["event_id"]: m for m in matches}


def fetch_live_results() -> List[Dict]:
    """
    主入口: 优先 ESPN, 失败用缓存
    返回 List[Dict] (72 场全部赛程, 含已完成 + 未踢)
    """
    matches = fetch_from_espn()
    if matches:
        save_cache(matches)
        return matches
    return load_cache()


# ============================================================
# Elo 动态更新
# ============================================================
def update_elo(elo: Dict[str, float], matches: List[Dict],
               k_factor: float = 60.0) -> Dict[str, float]:
    """
    根据已开赛的真实比赛, 更新每队 Elo
    K=60 (世界杯), 含进球差加成
    """
    updated = dict(elo)
    # 按日期排序, 让 Elo 演变有顺序
    sorted_matches = sorted(matches, key=lambda m: m.get("date", ""))
    for m in sorted_matches:
        if m.get("status") != "finished":
            continue
        a, b = m["team_a"], m["team_b"]
        if a not in updated or b not in updated:
            continue
        sa, sb = m["score_a"], m["score_b"]
        # ESPN 可能返回字符串, 转 int
        try:
            sa, sb = int(sa), int(sb)
        except (TypeError, ValueError):
            continue
        # 结果
        if sa > sb:
            s_a, s_b = 1.0, 0.0
        elif sa < sb:
            s_a, s_b = 0.0, 1.0
        else:
            s_a = s_b = 0.5
        # 期望
        e_a = 1.0 / (1.0 + 10 ** ((updated[b] - updated[a]) / 400.0))
        e_b = 1 - e_a
        # 进球差加成
        goal_diff = abs(sa - sb)
        mov = 1.0 + (goal_diff - 1) * 0.1
        K = k_factor * mov
        updated[a] += K * (s_a - e_a)
        updated[b] += K * (s_b - e_b)
    return updated


# ============================================================
# 近 5 场状态 (recent form)
# ============================================================
def compute_recent_form(matches: List[Dict]) -> Dict[str, float]:
    """
    给每队算"近况分" (0-10):
    胜 +3, 平 +1, 负 0; 取最近 5 场
    """
    sorted_matches = sorted(matches, key=lambda m: m.get("date", ""))
    team_points: Dict[str, List[int]] = {team: [] for team in ALL_TEAMS}
    for m in sorted_matches:
        if m.get("status") != "finished":
            continue
        a, b = m["team_a"], m["team_b"]
        sa, sb = m["score_a"], m["score_b"]
        if a not in team_points or b not in team_points:
            continue
        if sa is None or sb is None:
            continue
        if sa > sb:
            team_points[a].append(3); team_points[b].append(0)
        elif sa < sb:
            team_points[a].append(0); team_points[b].append(3)
        else:
            team_points[a].append(1); team_points[b].append(1)
    form = {}
    for team, pts in team_points.items():
        recent = pts[-5:] if len(pts) >= 5 else pts
        if not recent:
            form[team] = 5.0
        else:
            # 0-15 分归一化到 0-10
            form[team] = round(sum(recent) / len(recent) * 10 / 3, 1)
    return form


# ============================================================
# 便捷函数
# ============================================================
_cached_elo = None
_cached_form = None
_cached_matches = None


def get_updated_elo() -> Dict[str, float]:
    """主流程: 拿实时结果 → 更新 Elo (带缓存)"""
    global _cached_elo, _cached_matches
    if _cached_elo is not None:
        return _cached_elo
    matches = fetch_live_results()
    _cached_matches = matches
    _cached_elo = update_elo(INIT_ELO, matches)
    return _cached_elo


def get_recent_form() -> Dict[str, float]:
    """主流程: 拿实时结果 → 算近况分 (带缓存)"""
    global _cached_form
    if _cached_form is not None:
        return _cached_form
    matches = fetch_live_results()
    _cached_form = compute_recent_form(matches)
    return _cached_form


def get_all_matches() -> List[Dict]:
    """返回全部 72 场赛程 (含已完成 + 未踢)"""
    global _cached_matches
    if _cached_matches is None:
        fetch_live_results()
    return _cached_matches or []


if __name__ == "__main__":
    print("=== 从 ESPN 拉取真实比分 ===")
    matches = fetch_live_results()
    print(f"总场次: {len(matches)}")

    finished = [m for m in matches if m["status"] == "finished"]
    print(f"已结束: {len(finished)} 场")
    for m in finished:
        print(f"  {m['date']} | {m['group']} | {m['team_a']} {m['score_a']}-{m['score_b']} {m['team_b']}")

    print("\n=== Elo 更新后 ===")
    elo = get_updated_elo()
    deltas = []
    for team in ALL_TEAMS:
        delta = elo[team] - INIT_ELO[team]
        if abs(delta) > 0.5:
            deltas.append((team, delta))
    deltas.sort(key=lambda x: -x[1])
    for team, delta in deltas[:10]:
        sign = "+" if delta >= 0 else ""
        print(f"  {team:20s}: {INIT_ELO[team]:.0f} → {elo[team]:.0f} ({sign}{delta:.0f})")

    print("\n=== 近况分 (已踢过) ===")
    form = get_recent_form()
    played = sorted([(t, f) for t, f in form.items() if f > 0], key=lambda x: -x[1])
    for t, f in played[:10]:
        print(f"  {t:20s}: {f}/10")
