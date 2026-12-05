"""牌面编码：0..12 = 3..2，13 = 小王，14 = 大王。

只做数据与文本互转，不含任何规则。
"""
from __future__ import annotations

import re

RANK_NAMES: tuple[str, ...] = (
    "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2", "小王", "大王",
)

JOKER_SMALL = 13
JOKER_BIG = 14

# 顺子/连对/飞机最大只能到 A
CHAIN_MAX = 11
# 2 与王不能进顺子
CHAIN_MIN = 0

# 全副牌（每个 rank 的张数）
RANK_CAPACITY: dict[int, int] = {r: (1 if r >= JOKER_SMALL else 4) for r in range(15)}
FULL_DECK: tuple[int, ...] = tuple(
    r for r in range(15) for _ in range(RANK_CAPACITY[r])
)

# 解析用的别名，长别名放前面，避免 "10" 被拆成 "1"+"0"
_ALIASES: tuple[tuple[str, int], ...] = (
    ("小王", JOKER_SMALL), ("大王", JOKER_BIG),
    ("joker", JOKER_BIG), ("jokers", JOKER_SMALL),
    ("10", 7), ("t", 7), ("T", 7),
    ("j", 8), ("J", 8), ("q", 9), ("Q", 9), ("k", 10), ("K", 10),
    ("a", 11), ("A", 11), ("2", 12),
    ("3", 0), ("4", 1), ("5", 2), ("6", 3), ("7", 4), ("8", 5), ("9", 6),
)


def parse(text: str) -> list[int]:
    """把 "334455" / "3 3 4 4" / "10JQKA" / "小王大王" 解析成 rank 列表。

    解析失败抛 ValueError，错误信息里给出出错位置，方便手工录入时纠错。
    """
    s = text.strip()
    if not s:
        return []
    out: list[int] = []
    i = 0
    total = len(s)
    while i < total:
        if s[i] in " \t,，/|-":
            i += 1
            continue
        for token, rank in _ALIASES:
            if s.startswith(token, i):
                out.append(rank)
                i += len(token)
                break
        else:
            raise ValueError(f"无法识别的牌面 {s[i]!r}（位置 {i}）")
    return sorted(out)


def fmt(ranks) -> str:
    """rank 列表 → 便于阅读的字符串，两人之间空一格便于点牌核对。"""
    return " ".join(RANK_NAMES[r] for r in sorted(ranks))


def fmt_compact(ranks) -> str:
    """rank 列表 → 紧凑串（便于复制粘贴回输入框）。"""
    short = {"10": "T"}
    return "".join(short.get(RANK_NAMES[r], RANK_NAMES[r]) for r in sorted(ranks))


def counter(ranks) -> dict[int, int]:
    out: dict[int, int] = {}
    for r in ranks:
        out[r] = out.get(r, 0) + 1
    return out


def is_joker(rank: int) -> bool:
    return rank >= JOKER_SMALL


_EXTRACT = re.compile(r"(大王|小王|10|[3-9JQKA2jqkaTt])")


def extract(text: str) -> list[int]:
    """从混杂文本里尽量抽取牌面（用于粘贴日志/聊天记录）。"""
    out: list[int] = []
    for token in _EXTRACT.findall(text):
        out.extend(parse(token))
    return sorted(out)
