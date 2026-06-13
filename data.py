"""
2026 World Cup Predictor - 核心数据
48 队分组 (从 ESPN API 真实拉取) + 初始 Elo
"""
from typing import Dict, List

# 12 组 × 4 队 = 48 队 (来源: ESPN FIFA World Cup scoreboard, 2026-06-13)
GROUPS: Dict[str, List[str]] = {
    "A": ["Mexico", "South Africa", "South Korea", "Czechia"],
    "B": ["Canada", "Bosnia-Herzegovina", "Qatar", "Switzerland"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["United States", "Paraguay", "Australia", "Türkiye"],
    "E": ["Germany", "Curaçao", "Ivory Coast", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Cape Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Iraq", "Norway"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "Congo DR", "Uzbekistan", "Colombia"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}

# ESPN 队名 = 内部名 (统一, 不做转换)
ESPN_TO_INTERNAL: Dict[str, str] = {}

# 48 队初始 Elo (基于 FIFA 排名 + 历史换算)
# 队名统一用 ESPN 原始名 (避免转换)
INIT_ELO: Dict[str, float] = {
    # A
    "Mexico": 1750, "South Africa": 1480, "South Korea": 1755, "Czechia": 1720,
    # B
    "Canada": 1720, "Bosnia-Herzegovina": 1670, "Qatar": 1570, "Switzerland": 1820,
    # C
    "Brazil": 2120, "Morocco": 1840, "Haiti": 1380, "Scotland": 1740,
    # D
    "United States": 1780, "Paraguay": 1620, "Australia": 1700, "Türkiye": 1730,
    # E
    "Germany": 1980, "Curaçao": 1320, "Ivory Coast": 1700, "Ecuador": 1750,
    # F
    "Netherlands": 1960, "Japan": 1820, "Sweden": 1800, "Tunisia": 1600,
    # G
    "Belgium": 1880, "Egypt": 1660, "Iran": 1640, "New Zealand": 1380,
    # H
    "Spain": 2050, "Cape Verde": 1500, "Saudi Arabia": 1540, "Uruguay": 1860,
    # I
    "France": 2030, "Senegal": 1760, "Iraq": 1490, "Norway": 1780,
    # J
    "Argentina": 2110, "Algeria": 1680, "Austria": 1720, "Jordan": 1450,
    # K
    "Portugal": 1950, "Congo DR": 1480, "Uzbekistan": 1530, "Colombia": 1810,
    # L
    "England": 1960, "Croatia": 1820, "Ghana": 1530, "Panama": 1450,
}

# 48 队 (扁平列表)
ALL_TEAMS: List[str] = [t for teams in GROUPS.values() for t in teams]
assert len(ALL_TEAMS) == 48
assert all(t in INIT_ELO for t in ALL_TEAMS), "每队必须有 Elo"

# 队名中英对照 (前端显示)
TEAM_CN: Dict[str, str] = {
    "Mexico": "墨西哥", "South Africa": "南非", "South Korea": "韩国", "Czechia": "捷克",
    "Canada": "加拿大", "Bosnia-Herzegovina": "波黑", "Qatar": "卡塔尔", "Switzerland": "瑞士",
    "Brazil": "巴西", "Morocco": "摩洛哥", "Haiti": "海地", "Scotland": "苏格兰",
    "United States": "美国", "Paraguay": "巴拉圭", "Australia": "澳大利亚", "Türkiye": "土耳其",
    "Germany": "德国", "Curaçao": "库拉索", "Ivory Coast": "科特迪瓦", "Ecuador": "厄瓜多尔",
    "Netherlands": "荷兰", "Japan": "日本", "Sweden": "瑞典", "Tunisia": "突尼斯",
    "Belgium": "比利时", "Egypt": "埃及", "Iran": "伊朗", "New Zealand": "新西兰",
    "Spain": "西班牙", "Cape Verde": "佛得角", "Saudi Arabia": "沙特", "Uruguay": "乌拉圭",
    "France": "法国", "Senegal": "塞内加尔", "Iraq": "伊拉克", "Norway": "挪威",
    "Argentina": "阿根廷", "Algeria": "阿尔及利亚", "Austria": "奥地利", "Jordan": "约旦",
    "Portugal": "葡萄牙", "Congo DR": "民主刚果", "Uzbekistan": "乌兹别克", "Colombia": "哥伦比亚",
    "England": "英格兰", "Croatia": "克罗地亚", "Ghana": "加纳", "Panama": "巴拿马",
}


def team_cn(name: str) -> str:
    """队名中文化 (前端展示用)"""
    return TEAM_CN.get(name, name)
