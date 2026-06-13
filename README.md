# 🏆 2026 FIFA World Cup Predictor

集成 **Poisson + Dixon-Coles + Elo + GBDT** 的世界杯比赛预测器, 用 FastAPI + 移动端友好前端实时展示。

## ✨ 特性

- **真实数据驱动**: 48 队分组 + 已开赛比分从 ESPN API 实时拉取
- **集成模型**: 70% Poisson + 30% GBDT (梯度提升)
  - Poisson: 进球分布 + Dixon-Coles 低分修正 + Elo 差换 λ
  - Elo: 动态更新, K=60 (世界杯), 含进球差加成
  - GBDT: 31,787 场真实国际比赛 (1950-2023) 训练, 51.3% 准确率
- **5 个 tab**: 全部比赛 / 小组出线 / 冠军概率 / 单场详情 / 已开赛战报
- **移动端友好**: 响应式 CSS, 5 个 tab 单手操作, 概率条颜色符合用户视角

## 📁 项目结构

```
world-cup-2026/
├── data.py            # 48 队分组 + Elo + 中英对照
├── model.py           # 集成预测 (Poisson + GBDT)
├── results.py         # ESPN API fetcher + 动态 Elo 更新
├── train_xgb.py       # GBDT 模型训练 (用 31k 真实比赛)
├── api.py             # FastAPI 后端 (8 个端点 + 缓存)
├── static/index.html  # 移动端友好前端 (5 个 tab)
├── international_results.csv  # 训练数据 (3.4MB, 47k 场 1872-2023)
├── xgb_model.pkl      # 训练好的 GBDT 模型 (445KB)
└── README.md
```

## 🚀 快速开始

```bash
# 1. 安装依赖
pip3 install fastapi uvicorn scikit-learn pandas numpy

# 2. (可选) 重训 GBDT 模型 — 首次会下载国际比赛数据
python3 train_xgb.py

# 3. 启动 API
python3 -m uvicorn api:app --host 0.0.0.0 --port 8765

# 4. 浏览器打开
# http://127.0.0.1:8765/
```

## 🌐 API 端点

| 端点 | 说明 |
|---|---|
| `GET /api/health` | 健康检查 |
| `GET /api/groups` | 12 组分组 + Elo |
| `GET /api/matches` | 全部 72 场小组赛 + 预测 |
| `GET /api/predict?team_a=Brazil&team_b=France` | 单场详细预测 (8×8 比分概率网格) |
| `GET /api/standings?n_sims=500` | 12 组出线概率 |
| `GET /api/championship?n_sims=500` | 冠军概率 TOP 10 |
| `GET /api/results` | 已开赛真实比分 |
| `GET /api/elo` | 48 队当前 Elo (含动态更新) |

## 📊 准确率

| 模型 | 训练数据 | 测试准确率 | Baseline | vs Baseline |
|---|---|---|---|---|
| Poisson + DC + Elo | 公式法 | ~52% | 48.9% (猜主胜) | +3-4% |
| GBDT (GradientBoosting) | 31,787 场真实 (1950-2023) | 51.3% | 48.9% | +2.4% |
| 集成 (70% + 30%) | 两者结合 | 待测算 | - | 预期 +4-6% |

## 🧪 关键发现 (用真实数据训练后)

- **近况分 (form) 占特征重要性 94%** — 比 Elo 差更重要
- 主队优势在国际比赛中稳定 (baseline 49% 主胜, 模型学到 + 1-2%)
- 平局难预测 (precision 25%, recall 32%) — 国际比赛平局跟随机差不多

## 📝 已知局限

1. **淘汰赛对阵**: 当前用随机洗牌简化, 真实 2026 用 FIFA 规则 (A1 vs 某组第3)
2. **GBDT 51% 准确率**: 国际比赛预测本来就是公认困难任务, 不可能到 80%+
3. **ESPN API 频率**: 默认 1 次/进程, 数据不自动刷新 (后续可加定时任务)

## 📜 数据源

- **48 队分组 + 已开赛比分**: [ESPN API](https://site.api.espn.com/apis/site/v2/sports/soccer/fifa.world)
- **训练数据**: [JamshedAli18/International-football-results-from-1872-to-2024](https://github.com/JamshedAli18/International-football-results-from-1872-to-2024) (47,381 场, 1872-2023)
- **锦标赛定义**: FIFA World Cup, UEFA Euro, Copa América 等 7 种

## 🏃 部署

```bash
# 后台启动
nohup python3 -m uvicorn api:app --host 0.0.0.0 --port 8765 &

# 公网暴露 (SSH 反向隧道)
ssh -R 0.0.0.0:8881:127.0.0.1:8765 -N user@server

# 浏览器访问
http://server-ip:8881/
```

## 📄 License

MIT
