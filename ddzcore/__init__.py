"""斗地主军师核心引擎。

    cards   牌面编码与解析
    combo   牌型识别与比较
    gen     合法动作枚举
    split   手牌最优拆分（手数）
    tactics 快速压制 / 贪心拆分（模拟用）
    state   对局状态与记牌
    search  PIMC 出牌建议
"""
from .cards import RANK_NAMES, fmt, parse
from .combo import KIND_NAMES, Combo, beats, detect
from .gen import all_combos, combos_beating, find_finish
from .search import Advice, suggest
from .split import best_split, hands_left, split_strength
from .state import GameState, is_teammate, side

__all__ = [
    "RANK_NAMES", "fmt", "parse",
    "KIND_NAMES", "Combo", "beats", "detect",
    "all_combos", "combos_beating", "find_finish",
    "Advice", "suggest",
    "best_split", "hands_left", "split_strength",
    "GameState", "is_teammate", "side",
]
