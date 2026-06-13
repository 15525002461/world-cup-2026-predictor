"""
2026 FIFA World Cup Predictor
集成模型: Poisson + Dixon-Coles + Elo
对全部 104 场比赛输出比分 + 胜平负概率
"""
import math
import random
from collections import defaultdict
from itertools import combinations
from typing import Dict, List, Tuple

# ============================================================
# 1. 数据: 48 队分组 + 初始 Elo
# ============================================================
GROUPS = {
    "A": ["Mexico", "South Africa", "South Korea", "North Macedonia"],
    "B": ["Canada", "Italy", "Qatar", "Switzerland"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["USA", "Paraguay", "Australia", "Turkey"],
    "E": ["Germany", "Curaçao", "Ivory Coast", "Ecuador"],
    "F": ["Netherlands", "Japan", "Czechia", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Cape Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Bolivia", "Norway"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "DR Congo", "Uzbekistan", "Colombia"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}

INIT_ELO = {
    "Mexico": 1750, "South Africa": 1480, "South Korea": 1755, "North Macedonia": 1525,
    "Canada": 1720, "Italy": 1900, "Qatar": 1570, "Switzerland": 1820,
    "Brazil": 2120, "Morocco": 1840, "Haiti": 1380, "Scotland": 1740,
    "USA": 1780, "Paraguay": 1620, "Australia": 1700, "Turkey": 1730,
    "Germany": 1980, "Curaçao": 1320, "Ivory Coast": 1700, "Ecuador": 1750,
    "Netherlands": 1960, "Japan": 1820, "Czechia": 1720, "Tunisia": 1600,
    "Belgium": 1880, "Egypt": 1660, "Iran": 1640, "New Zealand": 1380,
    "Spain": 2050, "Cape Verde": 1500, "Saudi Arabia": 1540, "Uruguay": 1860,
    "France": 2030, "Senegal": 1760, "Bolivia": 1450, "Norway": 1780,
    "Argentina": 2110, "Algeria": 1680, "Austria": 1720, "Jordan": 1450,
    "Portugal": 1950, "DR Congo": 1480, "Uzbekistan": 1530, "Colombia": 1810,
    "England": 1960, "Croatia": 1820, "Ghana": 1530, "Panama": 1450,
}

# ============================================================
# 2. 模型 1: Elo 胜平负
# ============================================================
def elo_expected(home_elo: float, away_elo: float) -> float:
    """返回 home 胜率 (1/(1+10^((R_b - R_a)/400)))"""
    return 1.0 / (1.0 + 10 ** ((away_elo - home_elo) / 400.0))

def match_outcome_probs(elo_a: float, elo_b: float, neutral: bool = True) -> Tuple[float, float, float]:
    """Elo 模型胜平负: 中立场 + 平局修正
    实际平局率用经验 26% 调整
    """
    p_a_raw = elo_expected(elo_a, elo_b)
    # 重新分配到 胜/平/负
    p_draw = 0.26  # 经验值, 国际比赛平局率约 26%
    # 缩放胜/负使三者和为1
    scale = (1 - p_draw)
    p_a = p_a_raw * scale
    p_b = (1 - p_a_raw) * scale
    return p_a, p_draw, p_b

# ============================================================
# 3. 模型 2: Poisson 进球模型
# ============================================================
def poisson_pmf(k: int, lam: float) -> float:
    """泊松分布 P(X=k)"""
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam) * (lam ** k) / math.factorial(k)

def match_score_probs(lam_a: float, lam_b: float, max_goals: int = 7) -> Dict[Tuple[int, int], float]:
    """两队泊松λ, 算所有比分概率"""
    probs = {}
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            probs[(i, j)] = poisson_pmf(i, lam_a) * poisson_pmf(j, lam_b)
    return probs

# ============================================================
# 4. 模型 3: Dixon-Coles 修正
# ============================================================
def dixon_coles_correction(home: int, away: int, lam_h: float, lam_a: float, rho: float = -0.1) -> float:
    """低比分修正 (0-0, 1-0, 0-1, 1-1)"""
    if home == 0 and away == 0:
        return 1 - lam_h * lam_a * rho
    elif home == 0 and away == 1:
        return 1 + lam_h * rho
    elif home == 1 and away == 0:
        return 1 + lam_a * rho
    elif home == 1 and away == 1:
        return 1 - rho
    return 1.0

# ============================================================
# 5. 集成预测: 算 λ + 比分 + 胜平负
# ============================================================
def predict_match(team_a: str, team_b: str, elo: Dict[str, float] = None,
                  home_advantage: float = 0.0) -> Dict:
    """返回:
    - score_probs: {比分: 概率}
    - most_likely: 最可能比分
    - p_win/draw/loss: 胜平负
    - expected_goals_a/b: 期望进球
    """
    if elo is None:
        elo = INIT_ELO
    elo_a = elo.get(team_a, 1500) + home_advantage
    elo_b = elo.get(team_b, 1500)
    
    # 用 Elo 差计算 λ
    # 经验: 100 Elo 差 ≈ λ 倍率 1.4, 基线 λ = 1.35, 上限 ~4.5
    # 用 logistic 压缩避免极端值
    diff = elo_a - elo_b
    multiplier = 1.4 ** (diff / 100.0)
    multiplier = min(max(multiplier, 0.4), 3.3)  # 限制在 [0.4, 3.3]
    base = 1.35
    lam_a = base * multiplier
    lam_b = base * (1 / multiplier)
    
    # 算所有比分 (含DC修正)
    score_probs = {}
    for i in range(8):
        for j in range(8):
            p_poisson = poisson_pmf(i, lam_a) * poisson_pmf(j, lam_b)
            dc_factor = dixon_coles_correction(i, j, lam_a, lam_b, rho=-0.1)
            score_probs[(i, j)] = p_poisson * dc_factor
    # 归一
    total = sum(score_probs.values())
    score_probs = {k: v/total for k, v in score_probs.items()}
    
    # 胜平负
    p_win = sum(p for (s, p) in score_probs.items() if s[0] > s[1])
    p_draw = sum(p for (s, p) in score_probs.items() if s[0] == s[1])
    p_loss = 1 - p_win - p_draw
    
    # 最高概率比分
    most_likely = max(score_probs.items(), key=lambda x: x[1])
    
    return {
        "team_a": team_a, "team_b": team_b,
        "expected_goals_a": lam_a, "expected_goals_b": lam_b,
        "p_win": p_win, "p_draw": p_draw, "p_loss": p_loss,
        "most_likely_score": most_likely[0],
        "most_likely_prob": most_likely[1],
        "score_probs": score_probs,
    }

# ============================================================
# 6. 模拟全部比赛 + 蒙特卡洛跑10000次出冠军概率
# ============================================================
def generate_group_matches(groups: Dict[str, List[str]]) -> List[Tuple[str, str, str]]:
    """生成所有小组赛 match: (group, team_a, team_b)"""
    matches = []
    for grp, teams in groups.items():
        for a, b in combinations(teams, 2):
            matches.append((grp, a, b))
    return matches

def simulate_group(group_name: str, teams: List[str], n_sims: int = 10000) -> Dict[str, float]:
    """蒙特卡洛模拟小组赛, 返回 {队: 出线概率}"""
    matches = list(combinations(teams, 2))
    advance_counts = defaultdict(int)
    
    for _ in range(n_sims):
        standings = {t: {"pts": 0, "gd": 0, "gf": 0, "ga": 0} for t in teams}
        for a, b in matches:
            pred = predict_match(a, b)
            # 按完整比分概率采样 (不是只取最可能)
            scores = list(pred["score_probs"].items())
            # 加权随机
            r = _r.random()
            cum = 0.0
            ga, gb = 0, 0
            for (sa, sb), p in scores:
                cum += p
                if r <= cum:
                    ga, gb = sa, sb
                    break
            standings[a]["gf"] += ga
            standings[a]["ga"] += gb
            standings[b]["gf"] += gb
            standings[b]["ga"] += ga
            standings[a]["gd"] += ga - gb
            standings[b]["gd"] += gb - ga
            if ga > gb:
                standings[a]["pts"] += 3
            elif ga < gb:
                standings[b]["pts"] += 3
            else:
                standings[a]["pts"] += 1
                standings[b]["pts"] += 1
        # 排序: 点数>净胜>进球
        ranked = sorted(standings.items(), key=lambda x: (-x[1]["pts"], -x[1]["gd"], -x[1]["gf"]))
        for t in ranked[:2]:  # 前2名出线 (简化: 不算第3名比较)
            advance_counts[t[0]] += 1
    return {t: advance_counts[t] / n_sims for t in teams}

# ============================================================
# 7. 主流程
# ============================================================
if __name__ == "__main__":
    print("=" * 70)
    print("⚽ 2026 FIFA World Cup Predictor (集成 Poisson + DC + Elo)")
    print("=" * 70)
    
    # 算 Elo 胜平负 + 期望进球 (主模型)
    print("\n📋 全部 72 场小组赛比分预测:\n")
    group_matches = generate_group_matches(GROUPS)
    for grp, a, b in group_matches:
        pred = predict_match(a, b)
        ml = pred["most_likely_score"]
        print(f"  [{grp}] {a:15s} vs {b:15s} | "
              f"最可能 {ml[0]}-{ml[1]} ({pred['most_likely_prob']*100:.1f}%) | "
              f"胜/平/负 {pred['p_win']*100:.0f}/{pred['p_draw']*100:.0f}/{pred['p_loss']*100:.0f}% | "
              f"λ {pred['expected_goals_a']:.2f}-{pred['expected_goals_b']:.2f}")


# ============================================================
# 8. 完整版: 跑全部104场 + 小组出线 + 淘汰赛 + 冠军概率
# ============================================================
import random as _r
_r.seed(42)

def simulate_knockout_bracket(teams: List[str]) -> str:
    """单次模拟淘汰赛, 返回冠军队"""
    bracket = teams[:]
    _r.shuffle(bracket)  # 简化: 随机对阵 (真实是按FIFA规则的)
    while len(bracket) > 1:
        next_round = []
        for i in range(0, len(bracket) - 1, 2):  # 24队进32强按设计是 bracket 实际只有24
            a, b = bracket[i], bracket[i+1]
            pred = predict_match(a, b)
            win_p = pred["p_win"]
            draw_p = pred["p_draw"]
            r = _r.random()
            if r < win_p:
                winner = a
            elif r < win_p + draw_p:
                # 平局→点球: 用λ比例做"倾向"
                winner = a if pred["expected_goals_a"] > pred["expected_goals_b"] else b
            else:
                winner = b
            next_round.append(winner)
        bracket = next_round
    return bracket[0]

def simulate_knockout_n_times(qualified: List[str], n_sims: int = 3000) -> Dict[str, float]:
    """N次模拟淘汰赛, 返回 {队: 夺冠概率}"""
    champ_counts = defaultdict(int)
    for _ in range(n_sims):
        champ = simulate_knockout_bracket(qualified[:])
        champ_counts[champ] += 1
    total = sum(champ_counts.values())
    return {k: v/total for k, v in champ_counts.items()}


# ============================================================
# 9. 报告输出
# ============================================================
def print_full_report():
    print("=" * 70)
    print("⚽ 2026 FIFA World Cup — 完整预测报告")
    print("=" * 70)
    
    # === 第一部分: 72场小组赛
    print("\n" + "=" * 70)
    print("📋 PART 1: 72 场小组赛比分预测 (按组)")
    print("=" * 70)
    for grp, teams in GROUPS.items():
        print(f"\n【{grp}组】 {', '.join(teams)}")
        for a, b in combinations(teams, 2):
            pred = predict_match(a, b)
            ml = pred["most_likely_score"]
            print(f"   {a:15s} vs {b:15s}: "
                  f"最可能 {ml[0]}-{ml[1]} ({pred['most_likely_prob']*100:.1f}%)  "
                  f"胜/平/负 {pred['p_win']*100:.0f}/{pred['p_draw']*100:.0f}/{pred['p_loss']*100:.0f}%")
    
    # === 第二部分: 小组出线概率
    print("\n" + "=" * 70)
    print("📊 PART 2: 小组出线概率 (蒙特卡洛 2000 次)")
    print("=" * 70)
    qualified = []  # 出线的 24 队 = 12组前2
    third_place = []  # 各组第3名 (用 2000 次平均胜率近似"实力")
    for grp, teams in GROUPS.items():
        advance = simulate_group(grp, teams, n_sims=2000)
        # 按出线概率排序
        sorted_teams = sorted(advance.items(), key=lambda x: -x[1])
        print(f"\n【{grp}组】出线预测:")
        for t, p in sorted_teams:
            mark = "✅" if p > 0.55 else ("⚠️" if p > 0.30 else "❌")
            print(f"   {mark} {t:20s}: {p*100:5.1f}%")
        # 取前2 + 第3
        qualified.extend([t for t, _ in sorted_teams[:2]])
        third_place.append((grp, sorted_teams[2][0], sorted_teams[2][1]))
    
    # 8 个最佳第3 (按概率从高到低)
    third_place.sort(key=lambda x: -x[2])
    extra_8 = [t for _, t, _ in third_place[:8]]
    print(f"\n   8 个最佳第3晋级: {extra_8}")
    
    qualified.extend(extra_8)
    print(f"\n   出线32强: {len(qualified)} 队")
    assert len(qualified) == 32, f"应该32队, 实际{len(qualified)}"
    
    # === 第三部分: 冠军概率
    print("\n" + "=" * 70)
    print("🏆 PART 3: 冠军概率 (蒙特卡洛 3000 次淘汰赛)")
    print("=" * 70)
    champ_probs = simulate_knockout_n_times(qualified, n_sims=3000)
    sorted_champs = sorted(champ_probs.items(), key=lambda x: -x[1])
    for i, (t, p) in enumerate(sorted_champs[:10], 1):
        bar = "█" * int(p * 200)
        print(f"   {i:2d}. {t:15s} {p*100:5.2f}%  {bar}")
    if len(sorted_champs) > 10:
        others = sum(p for _, p in sorted_champs[10:])
        print(f"   其余 {len(sorted_champs)-10} 队合计: {others*100:.2f}%")
    
    # === 第四部分: 一句话总结
    print("\n" + "=" * 70)
    print("🎯 总结")
    print("=" * 70)
    top3 = sorted_champs[:3]
    print(f"   最可能冠军: {top3[0][0]} ({top3[0][1]*100:.1f}%)")
    print(f"   决赛概率最高3队: {' | '.join(f'{t} {p*100:.1f}%' for t, p in top3)}")


if __name__ == "__main__":
    print_full_report()
