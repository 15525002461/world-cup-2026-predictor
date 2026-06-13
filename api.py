"""
2026 World Cup Predictor - FastAPI 后端
端点:
  GET  /                  → 主页 (HTML)
  GET  /api/groups        → 12 组分组
  GET  /api/matches       → 全部 72 场小组赛
  GET  /api/predict       → 单场预测 (?team_a=Brazil&team_b=France)
  GET  /api/standings     → 12 组预测出线概率
  GET  /api/championship  → 冠军概率 TOP 10
  GET  /api/results       → 已开赛真实结果
  GET  /api/elo           → 48 队当前 Elo (含动态更新)
  GET  /api/health        → 健康检查
"""
import random
from collections import defaultdict
from itertools import combinations
from typing import Dict, List

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import os

from data import GROUPS, ALL_TEAMS, INIT_ELO, team_cn
from model import predict_match, predict_match_ensemble
from results import (
    load_results, get_updated_elo, get_recent_form, fetch_live_results
)

app = FastAPI(title="2026 World Cup Predictor", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# 静态文件 (HTML)
# ============================================================
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(STATIC_DIR, exist_ok=True)


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = os.path.join(STATIC_DIR, "index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()


# ============================================================
# API 端点
# ============================================================
@app.get("/api/health")
def health():
    return {"status": "ok", "version": app.version}


@app.get("/api/groups")
def api_groups():
    """12 组分组 (中英对照)"""
    return {
        "groups": [
            {
                "group": grp,
                "teams": [{"en": t, "cn": team_cn(t), "elo": get_updated_elo().get(t, 0)} for t in teams]
            }
            for grp, teams in GROUPS.items()
        ]
    }


@app.get("/api/matches")
def api_matches():
    """72 场小组赛 + 预测"""
    elo = get_updated_elo()
    form = get_recent_form()
    matches = []
    for grp, teams in GROUPS.items():
        for a, b in combinations(teams, 2):
            pred = predict_match_ensemble(a, b, elo=elo, recent_form=form)
            matches.append({
                "group": grp,
                "team_a": {"en": a, "cn": team_cn(a)},
                "team_b": {"en": b, "cn": team_cn(b)},
                "most_likely_score": pred["most_likely_score"],
                "most_likely_prob": pred["most_likely_prob"],
                "p_win": pred["p_win"],
                "p_draw": pred["p_draw"],
                "p_loss": pred["p_loss"],
                "expected_goals_a": pred["expected_goals_a"],
                "expected_goals_b": pred["expected_goals_b"],
                "score_probs": pred["score_probs"],
                "ensemble_weights": pred.get("ensemble_weights", {}),
            })
    return {"matches": matches, "total": len(matches)}


@app.get("/api/predict")
def api_predict(team_a: str = Query(...), team_b: str = Query(...)):
    """单场详细预测"""
    if team_a not in ALL_TEAMS or team_b not in ALL_TEAMS:
        raise HTTPException(400, f"队名必须来自48队, 检查 /api/groups")
    elo = get_updated_elo()
    form = get_recent_form()
    pred = predict_match_ensemble(team_a, team_b, elo=elo, recent_form=form)
    return {
        "team_a": {"en": team_a, "cn": team_cn(team_a)},
        "team_b": {"en": team_b, "cn": team_cn(team_b)},
        "most_likely_score": pred["most_likely_score"],
        "most_likely_prob": pred["most_likely_prob"],
        "p_win": pred["p_win"],
        "p_draw": pred["p_draw"],
        "p_loss": pred["p_loss"],
        "expected_goals_a": pred["expected_goals_a"],
        "expected_goals_b": pred["expected_goals_b"],
        "score_probs": pred["score_probs"],
        "ensemble_weights": pred.get("ensemble_weights", {}),
        "form_a": form.get(team_a, 5.0),
        "form_b": form.get(team_b, 5.0),
    }


@app.get("/api/standings")
def api_standings(n_sims: int = 1500):
    """12 组出线概率 (蒙特卡洛) — 带缓存"""
    import os, time
    cache_path = os.path.join(os.path.dirname(__file__), "standings_cache.json")
    cache_ttl = 3600
    if os.path.exists(cache_path):
        age = time.time() - os.path.getmtime(cache_path)
        if age < cache_ttl:
            import json
            with open(cache_path, "r") as f:
                return json.load(f)
    # 重新计算
    random.seed(42)
    elo = get_updated_elo()
    form = get_recent_form()
    standings = []
    for grp, teams in GROUPS.items():
        advance = _simulate_group(grp, teams, min(n_sims, 800), elo, form)
        ranked = sorted(advance.items(), key=lambda x: -x[1])
        standings.append({
            "group": grp,
            "teams": [
                {
                    "en": t, "cn": team_cn(t),
                    "advance_prob": p,
                    "rank": i + 1,
                }
                for i, (t, p) in enumerate(ranked)
            ]
        })
    result = {"standings": standings, "n_sims": min(n_sims, 800)}
    import json
    with open(cache_path, "w") as f:
        json.dump(result, f)
    return result


@app.get("/api/championship")
def api_championship(n_sims: int = 2000):
    """冠军概率 TOP 10 (蒙特卡洛模拟淘汰赛) — 带缓存"""
    import os, time
    cache_path = os.path.join(os.path.dirname(__file__), "championship_cache.json")
    cache_ttl = 3600  # 1 小时
    # 读缓存
    if os.path.exists(cache_path):
        age = time.time() - os.path.getmtime(cache_path)
        if age < cache_ttl:
            import json
            with open(cache_path, "r") as f:
                return json.load(f)
    # 重新计算
    random.seed(42)
    elo = get_updated_elo()
    form = get_recent_form()
    qualified = _get_qualified_32(elo, form, n_sims=min(n_sims, 800))  # 限制 800 防超时
    champ_counts = defaultdict(int)
    for _ in range(min(n_sims, 800)):
        champ = _simulate_knockout(qualified[:], elo, form)
        champ_counts[champ] += 1
    total = sum(champ_counts.values())
    rankings = [
        {"en": t, "cn": team_cn(t), "prob": c / total}
        for t, c in sorted(champ_counts.items(), key=lambda x: -x[1])
    ]
    result = {
        "championship": rankings[:10],
        "n_sims": min(n_sims, 800),
        "qualified_32": [{"en": t, "cn": team_cn(t)} for t in qualified]
    }
    import json
    with open(cache_path, "w") as f:
        json.dump(result, f)
    return result


@app.get("/api/results")
def api_results():
    """已开赛真实结果"""
    from results import fetch_live_results
    matches = fetch_live_results()
    finished = [m for m in matches if m["status"] == "finished"]
    return {
        "results": [
            {
                "date": m["date"],
                "team_a": {"en": m["team_a"], "cn": team_cn(m["team_a"])},
                "team_b": {"en": m["team_b"], "cn": team_cn(m["team_b"])},
                "score_a": m["score_a"],
                "score_b": m["score_b"],
                "status": m["status"],
                "stage": m.get("stage", "group"),
                "group": m.get("group", ""),
            }
            for m in sorted(finished, key=lambda x: x.get("date", ""))
        ],
        "total_finished": len(finished),
        "total_scheduled": len(matches),
    }


@app.get("/api/elo")
def api_elo():
    """48 队 Elo (含开赛动态更新)"""
    elo = get_updated_elo()
    return {
        "elo": [
            {
                "en": t, "cn": team_cn(t),
                "initial": INIT_ELO.get(t, 1500),
                "current": round(elo.get(t, 1500), 0),
                "delta": round(elo.get(t, 1500) - INIT_ELO.get(t, 1500), 0)
            }
            for t in ALL_TEAMS
        ]
    }


# ============================================================
# 内部: 蒙特卡洛小组赛 + 淘汰赛
# ============================================================
def _simulate_group(group_name: str, teams: List[str], n_sims: int,
                    elo: Dict, form: Dict) -> Dict[str, float]:
    """跑 n_sims 次小组赛, 返回 {队: 出线概率}"""
    matches = list(combinations(teams, 2))
    advance_counts = defaultdict(int)
    for _ in range(n_sims):
        standings = {t: {"pts": 0, "gd": 0, "gf": 0} for t in teams}
        for a, b in matches:
            pred = predict_match_ensemble(a, b, elo=elo, recent_form=form)
            scores = list(pred["score_probs"].items())  # [("0-1", 0.12), ...]
            r = random.random()
            cum = 0.0
            ga, gb = 0, 0
            for score_str, p in scores:
                cum += p
                if r <= cum:
                    parts = score_str.split("-")
                    ga, gb = int(parts[0]), int(parts[1])
                    break
            standings[a]["gf"] += ga
            standings[b]["gf"] += gb
            standings[a]["gd"] += ga - gb
            standings[b]["gd"] += gb - ga
            if ga > gb:
                standings[a]["pts"] += 3
            elif ga < gb:
                standings[b]["pts"] += 3
            else:
                standings[a]["pts"] += 1
                standings[b]["pts"] += 1
        ranked = sorted(standings.items(), key=lambda x: (-x[1]["pts"], -x[1]["gd"], -x[1]["gf"]))
        for t in ranked[:2]:
            advance_counts[t[0]] += 1
    return {t: advance_counts[t] / n_sims for t in teams}


def _get_qualified_32(elo: Dict, form: Dict, n_sims: int = 1500) -> List[str]:
    """跑小组赛, 取 12组×前2 + 8 个第3 = 32 强"""
    qualified = []
    third_place = []
    for grp, teams in GROUPS.items():
        advance = _simulate_group(grp, teams, n_sims, elo, form)
        sorted_teams = sorted(advance.items(), key=lambda x: -x[1])
        qualified.extend([t for t, _ in sorted_teams[:2]])
        third_place.append((sorted_teams[2][0], sorted_teams[2][1]))
    third_place.sort(key=lambda x: -x[1])
    extra_8 = [t for t, _ in third_place[:8]]
    qualified.extend(extra_8)
    return qualified


def _simulate_knockout(qualified: List[str], elo: Dict, form: Dict) -> str:
    """单次淘汰赛模拟, 返回冠军"""
    bracket = qualified[:]
    random.shuffle(bracket)
    while len(bracket) > 1:
        next_round = []
        for i in range(0, len(bracket) - 1, 2):
            a, b = bracket[i], bracket[i + 1]
            pred = predict_match_ensemble(a, b, elo=elo, recent_form=form)
            win_p = pred["p_win"]
            draw_p = pred["p_draw"]
            r = random.random()
            if r < win_p:
                winner = a
            elif r < win_p + draw_p:
                winner = a if pred["expected_goals_a"] > pred["expected_goals_b"] else b
            else:
                winner = b
            next_round.append(winner)
        bracket = next_round
    return bracket[0]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8765, log_level="info")
