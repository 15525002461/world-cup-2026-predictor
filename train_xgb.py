"""
2026 World Cup Predictor - XGBoost 模型训练
D 部分 v2: 用真实国际比赛数据库 (47k 场 1872-2024) 训练胜平负分类器
- 特征: Elo 差, Elo 主, Elo 客, 主队近况, 客队近况, 是否大赛, 是否中立场
- 目标: 多分类 0=客胜, 1=平, 2=主胜
- 数据源: github.com/JamshedAli18/International-football-results-from-1872-to-2024
"""
import os
import pickle
import urllib.request
import numpy as np
import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/JamshedAli18/International-football-results-from-1872-to-2024/main/results.csv"
DATA_PATH = os.path.join(os.path.dirname(__file__), "international_results.csv")


# ============================================================
# 1. 下载数据
# ============================================================
def download_data() -> str:
    if os.path.exists(DATA_PATH):
        print(f"✅ 已有数据 {DATA_PATH}")
        return DATA_PATH
    print(f"📥 下载真实国际比赛数据...")
    req = urllib.request.Request(DATA_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = r.read().decode("utf-8")
    with open(DATA_PATH, "w", encoding="utf-8") as f:
        f.write(data)
    print(f"✅ 已保存 {len(data)} bytes 到 {DATA_PATH}")
    return DATA_PATH


# ============================================================
# 2. Elo 引擎 (真实数据用)
# ============================================================
def compute_elo_history(df: pd.DataFrame, k_factor: float = 32.0,
                        initial_elo: float = 1500.0) -> pd.DataFrame:
    """
    按时间顺序遍历所有比赛, 给每场计算 pre-match Elo 差
    返回: df 增加列 [home_elo_pre, away_elo_pre, elo_diff]
    """
    elo: dict = {}
    home_elo_pre, away_elo_pre, elo_diffs = [], [], []
    df = df.sort_values("date").reset_index(drop=True)

    for _, row in df.iterrows():
        h, a = row["home_team"], row["away_team"]
        if h not in elo:
            elo[h] = initial_elo
        if a not in elo:
            elo[a] = initial_elo
        # 记录赛前 Elo
        eh, ea = elo[h], elo[a]
        home_elo_pre.append(eh)
        away_elo_pre.append(ea)
        elo_diffs.append(eh - ea)
        # 主客场优势
        is_neutral = bool(row.get("neutral", False))
        home_adv = 0 if is_neutral else 50
        # 期望胜率
        e_h = 1.0 / (1.0 + 10 ** ((ea - eh - home_adv) / 400.0))
        e_a = 1.0 - e_h
        # 实际结果
        sh, sa = row["home_score"], row["away_score"]
        if sh > sa:
            s_h, s_a = 1.0, 0.0
        elif sh < sa:
            s_h, s_a = 0.0, 1.0
        else:
            s_h = s_a = 0.5
        # 进球差加成
        mov = 1.0 + (abs(sh - sa) - 1) * 0.1
        K = k_factor * mov
        elo[h] = eh + K * (s_h - e_h)
        elo[a] = ea + K * (s_a - e_a)

    df["home_elo_pre"] = home_elo_pre
    df["away_elo_pre"] = away_elo_pre
    df["elo_diff"] = elo_diffs
    return df


# ============================================================
# 3. 近 5 场状态
# ============================================================
def compute_recent_form(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """
    给每场算主客队赛前近 n 场得分 (0-10):
    胜 +3, 平 +1, 负 0
    """
    df = df.sort_values("date").reset_index(drop=True)
    team_results: dict = {}  # team -> list of (date, points)
    form_h, form_a = [], []
    for _, row in df.iterrows():
        h, a = row["home_team"], row["away_team"]
        sh, sa = row["home_score"], row["away_score"]
        if h not in team_results:
            team_results[h] = []
        if a not in team_results:
            team_results[a] = []
        # 算主客赛前近 n 场
        h_pts = [p for _, p in team_results[h][-n:]]
        a_pts = [p for _, p in team_results[a][-n:]]
        h_score = sum(h_pts) / max(len(h_pts), 1) * 10 / 3 if h_pts else 5.0
        a_score = sum(a_pts) / max(len(a_pts), 1) * 10 / 3 if a_pts else 5.0
        form_h.append(min(h_score, 10.0))
        form_a.append(min(a_score, 10.0))
        # 记录本场结果
        date = row["date"]
        if sh > sa:
            team_results[h].append((date, 3)); team_results[a].append((date, 0))
        elif sh < sa:
            team_results[h].append((date, 0)); team_results[a].append((date, 3))
        else:
            team_results[h].append((date, 1)); team_results[a].append((date, 1))

    df["form_home"] = form_h
    df["form_away"] = form_a
    return df


# ============================================================
# 4. 训练
# ============================================================
def train_xgboost_v2():
    """用真实国际比赛训练"""
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report

    # 下载数据
    download_data()
    df = pd.read_csv(DATA_PATH)
    print(f"📊 原始数据: {len(df)} 场, 时间 {df['date'].min()} - {df['date'].max()}")
    print(f"   队数: {df['home_team'].nunique()} 主场 + {df['away_team'].nunique()} 客场")
    print(f"   锦标赛类型: {df['tournament'].nunique()} 种")

    # 过滤: 1950 年后 (现代足球, 数据质量高)
    df = df[df["date"] >= "1950-01-01"].copy()
    print(f"   1950+ 过滤后: {len(df)} 场")

    # 算 Elo + 近况
    print("⚙️ 算 Elo 历史 + 近 5 场状态...")
    df = compute_elo_history(df)
    df = compute_recent_form(df)
    print(f"   准备好的样本: {len(df)} 场")

    # 特征工程
    df["is_major"] = df["tournament"].isin([
        "FIFA World Cup", "UEFA Euro", "Copa América", "Africa Cup of Nations",
        "AFC Asian Cup", "CONCACAF Gold Cup", "UEFA Nations League",
    ]).astype(int)
    df["is_neutral"] = df["neutral"].astype(int)
    # elo_diff 仍然用 (对预测仍然有信息, 只是 permutation importance 在 class_weight 下不明显)

    # 特征矩阵
    feat_names = ["elo_diff", "form_home", "form_away", "is_major", "is_neutral"]
    X = df[feat_names].values
    # 目标: 0=客胜, 1=平, 2=主胜
    def _outcome(r):
        if r["home_score"] > r["away_score"]:
            return 2
        elif r["home_score"] < r["away_score"]:
            return 0
        else:
            return 1
    y = df.apply(_outcome, axis=1).values

    # 训练/测试 8:2 (按时间切分, 更真实)
    split = int(len(df) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    print(f"   训练集: {len(X_train)} (1950-{df.iloc[split]['date'][:7]})")
    print(f"   测试集: {len(X_test)} ({df.iloc[split]['date'][:7]}-{df.iloc[-1]['date'][:7]})")

    # 类别分布
    from collections import Counter
    train_dist = Counter(y_train)
    print(f"   训练集类别分布: 客胜={train_dist[0]} 平={train_dist[1]} 主胜={train_dist[2]}")

    # 训练 (不用 class_weight, 用更深树 + 调优, 目标超越 baseline 49%)
    print("🤖 训练 HistGradientBoosting (真实数据, 5 特征)...")
    from sklearn.ensemble import HistGradientBoostingClassifier
    model = HistGradientBoostingClassifier(
        max_iter=500, max_depth=8, learning_rate=0.05,
        l2_regularization=1.0,
        random_state=42,
    )
    model.fit(X_train, y_train)

    # 评估
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n✅ 测试集准确率: {acc*100:.2f}%")
    print(f"   baseline (总是猜主胜): {max(Counter(y_test).values())/len(y_test)*100:.2f}%")

    # 详细报告
    print("\n分类报告:")
    print(classification_report(y_test, y_pred, target_names=["客胜", "平", "主胜"]))

    # 特征重要性 (permutation importance, HistGB 没 feature_importances_)
    from sklearn.inspection import permutation_importance
    print("计算 permutation 特征重要性...")
    perm_imp = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=42)
    print("特征重要性 (permutation):")
    for name, imp in sorted(zip(feat_names, perm_imp.importances_mean), key=lambda x: -x[1]):
        std = perm_imp.importances_std[feat_names.index(name)]
        print(f"  {name:15s}: {imp:.4f} ± {std:.4f} {'█' * int(max(imp, 0) * 50)}")

    # 保存
    bundle = {
        "model": model,
        "features": feat_names,
        "accuracy": acc,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "training_data": "International Football Results 1950-2024 (47k games)",
    }
    model_path = os.path.join(os.path.dirname(__file__), "xgb_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\n✅ 模型已保存到 {model_path}")
    return bundle


if __name__ == "__main__":
    train_xgboost_v2()
