"""
2026 World Cup Predictor - 集成预测模型
Model 1: Poisson 进球分布
Model 2: Dixon-Coles 低分修正
Model 3: Elo 差换 λ
Model 4 (新): XGBoost 集成 (在 data 不足时降级到 Poisson)
"""
import math
from collections import defaultdict
from typing import Dict, Tuple, Optional
from data import INIT_ELO


# ============================================================
# Model 1+2+3: Poisson + Dixon-Coles + Elo
# ============================================================
def poisson_pmf(k: int, lam: float) -> float:
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def dixon_coles_correction(home: int, away: int, lam_h: float, lam_a: float, rho: float = -0.1) -> float:
    if home == 0 and away == 0:
        return 1 - lam_h * lam_a * rho
    elif home == 0 and away == 1:
        return 1 + lam_h * rho
    elif home == 1 and away == 0:
        return 1 + lam_a * rho
    elif home == 1 and away == 1:
        return 1 - rho
    return 1.0


def elo_expected(elo_a: float, elo_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((elo_b - elo_a) / 400.0))


def predict_match(team_a: str, team_b: str,
                  elo: Optional[Dict[str, float]] = None,
                  home_advantage: float = 0.0,
                  max_goals: int = 7) -> Dict:
    """
    返回:
      - team_a/b
      - expected_goals_a/b (λ)
      - p_win/draw/loss
      - most_likely_score, most_likely_prob
      - score_probs: {(g_a, g_b): prob}
      - xgb_probs: XGBoost 预测 (若有) 否则 None
    """
    if elo is None:
        elo = INIT_ELO
    elo_a = elo.get(team_a, 1500) + home_advantage
    elo_b = elo.get(team_b, 1500)

    # Elo 差 → λ (100 Elo差 = 1.4x 进球率)
    diff = elo_a - elo_b
    multiplier = 1.4 ** (diff / 100.0)
    multiplier = min(max(multiplier, 0.4), 3.3)  # 限制极端值
    base = 1.35
    lam_a = base * multiplier
    lam_b = base * (1 / multiplier)

    # Poisson + DC 修正
    score_probs = {}
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            p_poisson = poisson_pmf(i, lam_a) * poisson_pmf(j, lam_b)
            dc_factor = dixon_coles_correction(i, j, lam_a, lam_b, rho=-0.1)
            score_probs[(i, j)] = p_poisson * dc_factor
    total = sum(score_probs.values())
    score_probs = {k: v / total for k, v in score_probs.items()}

    p_win = sum(p for (s, p) in score_probs.items() if s[0] > s[1])
    p_draw = sum(p for (s, p) in score_probs.items() if s[0] == s[1])
    p_loss = 1 - p_win - p_draw
    most_likely = max(score_probs.items(), key=lambda x: x[1])

    return {
        "team_a": team_a, "team_b": team_b,
        "expected_goals_a": round(lam_a, 3),
        "expected_goals_b": round(lam_b, 3),
        "p_win": round(p_win, 4),
        "p_draw": round(p_draw, 4),
        "p_loss": round(p_loss, 4),
        "most_likely_score": list(most_likely[0]),
        "most_likely_prob": round(most_likely[1], 4),
        "score_probs": {f"{k[0]}-{k[1]}": round(v, 4) for k, v in score_probs.items()},
    }


# ============================================================
# Model 4: 梯度提升集成 (D 部分) - 替代 XGBoost (无 libomp 依赖)
# ============================================================
_GB_MODEL = None
_GB_FEATURES = None


def try_load_gb():
    """尝试加载预训练梯度提升模型, 不存在返回 None"""
    global _GB_MODEL, _GB_FEATURES
    if _GB_MODEL is not None:
        return _GB_MODEL
    try:
        import pickle, os
        model_path = os.path.join(os.path.dirname(__file__), "xgb_model.pkl")
        if not os.path.exists(model_path):
            return None
        with open(model_path, "rb") as f:
            bundle = pickle.load(f)
        # 兼容旧格式 (直接是 model 对象) 和新格式 (dict 含 model/features)
        if isinstance(bundle, dict) and "model" in bundle:
            _GB_MODEL = bundle
            _GB_FEATURES = bundle.get("features", [])
        else:
            # 旧格式: 兼容
            _GB_MODEL = {"model": bundle, "features": []}
            _GB_FEATURES = []
        return _GB_MODEL
    except Exception:
        return None


def predict_with_gb(team_a: str, team_b: str, elo: Dict[str, float],
                    recent_form: Optional[Dict[str, int]] = None,
                    is_major: bool = True) -> Optional[Dict]:
    """
    梯度提升预测胜平负概率
    返回 {"p_win", "p_draw", "p_loss"} 或 None (模型未训练)
    """
    model_bundle = try_load_gb()
    if model_bundle is None:
        return None
    model = model_bundle["model"]
    feature_names = model_bundle.get("features", [])

    import numpy as np
    elo_a = elo.get(team_a, 1500)
    elo_b = elo.get(team_b, 1500)
    elo_diff = elo_a - elo_b

    form_a = (recent_form or {}).get(team_a, 5.0)
    form_b = (recent_form or {}).get(team_b, 5.0)

    # 按模型实际特征顺序构造输入
    feat_values = {
        "elo_diff": elo_diff,
        "home_elo_pre": elo_a,  # team_a 当主队
        "away_elo_pre": elo_b,
        "form_home": form_a,
        "form_away": form_b,
        "is_major": 1 if is_major else 0,
        "is_neutral": 0,  # 世界杯基本都是中立场
    }
    X = np.array([[feat_values.get(f, 0) for f in feature_names]])
    probs = model.predict_proba(X)[0]
    # sklearn GBDT 的 classes_ 顺序: 0=客胜, 1=平, 2=主胜
    return {
        "p_loss": float(probs[0]),  # team_a 输
        "p_draw": float(probs[1]),
        "p_win": float(probs[2]),   # team_a 赢
    }


# ============================================================
# 集成: Poisson + GBDT 加权投票
# ============================================================
def predict_match_ensemble(team_a: str, team_b: str,
                           elo: Optional[Dict[str, float]] = None,
                           home_advantage: float = 0.0,
                           recent_form: Optional[Dict[str, int]] = None) -> Dict:
    """
    集成预测: Poisson 占 70%, GBDT 占 30% (若 GBDT 可用)
    """
    poisson_pred = predict_match(team_a, team_b, elo, home_advantage)
    gb_pred = predict_with_gb(team_a, team_b, elo or INIT_ELO, recent_form)

    if gb_pred is None:
        poisson_pred["ensemble_weights"] = {"poisson": 1.0, "gbdt": 0.0}
        return poisson_pred

    w_p, w_g = 0.7, 0.3
    ensemble = {
        "team_a": team_a, "team_b": team_b,
        "expected_goals_a": poisson_pred["expected_goals_a"],
        "expected_goals_b": poisson_pred["expected_goals_b"],
        "p_win": round(w_p * poisson_pred["p_win"] + w_g * gb_pred["p_win"], 4),
        "p_draw": round(w_p * poisson_pred["p_draw"] + w_g * gb_pred["p_draw"], 4),
        "p_loss": round(w_p * poisson_pred["p_loss"] + w_g * gb_pred["p_loss"], 4),
        "most_likely_score": poisson_pred["most_likely_score"],
        "most_likely_prob": poisson_pred["most_likely_prob"],
        "score_probs": poisson_pred["score_probs"],
        "ensemble_weights": {"poisson": w_p, "gbdt": w_g},
    }
    return ensemble
