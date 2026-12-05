"""DouZero 决策后端。

DouZero（快手，ICML 2021）用自对弈强化学习训练，是公开的斗地主最强基线之一。
权重放在 ``douzero_src/baselines/douzero_WP/{landlord,landlord_up,landlord_down}.ckpt``，
随仓库一起提供；也可以用环境变量 DDZ_DOUZERO_ROOT 指向自己的副本。
"""
from __future__ import annotations

import logging
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from .cards import RANK_NAMES
from .combo import KIND_NAMES, Combo, detect
from .gen import combos_beating
from .split import best_split
from .state import GameState, side

log = logging.getLogger("douzero")

from .paths import douzero_root  # noqa: E402

DEFAULT_ROOT = douzero_root()
POSITIONS = ("landlord", "landlord_up", "landlord_down")

# 我的 rank(0..14 = 3..2,小王,大王) <-> DouZero 的牌面码
RANK2ENV = {0: 3, 1: 4, 2: 5, 3: 6, 4: 7, 5: 8, 6: 9, 7: 10, 8: 11,
            9: 12, 10: 13, 11: 14, 12: 17, 13: 20, 14: 30}
ENV2RANK = {v: k for k, v in RANK2ENV.items()}


def cap4(codes: list[int]) -> list[int]:
    """同一张牌最多保留 4 张。

    DouZero 的 _cards2array 用 `NumOnes2Array[num_times]` 查表，而那张表只有
    0..4 五个键 —— 某张牌一旦出现 5 张或 6 张，它就抛 `KeyError: 6`，
    表现是控制台疯狂刷「DouZero 推理失败，改用 PIMC：6」，一路退回 PIMC。

    重复记账（同一手牌被记两次）或识别抖动都会造出这种数据，而 DouZero
    对此没有任何容错。所以每张牌喂进去之前先按牌面截断。
    """
    cnt = Counter(codes)
    out: list[int] = []
    for code, n in cnt.items():
        out.extend([code] * min(n, 4))
    return out


def position_of(landlord: int, me: int = 0) -> str:
    """出牌顺序 0→1→2；地主的下家是 landlord_down，上家是 landlord_up。"""
    if landlord == me:
        return "landlord"
    if landlord == (me + 1) % 3:
        return "landlord_up"
    return "landlord_down"


class DouZeroAdvisor:
    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root) if root else DEFAULT_ROOT
        self.ckpt_dir = self.root / "baselines" / "douzero_WP"
        missing = [p for p in POSITIONS if not (self.ckpt_dir / f"{p}.ckpt").exists()]
        if missing:
            raise FileNotFoundError(f"缺少 DouZero 权重: {missing}（目录 {self.ckpt_dir}）")
        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))
        self.agents: dict[str, object] = {}
        self._DeepAgent = None

    def _agent(self, position: str):
        """按座位懒加载：一开始不知道自己是地主还是农民，先把启动速度让出来。"""
        if position not in self.agents:
            if self._DeepAgent is None:
                from douzero.evaluation.deep_agent import DeepAgent
                self._DeepAgent = DeepAgent
            self.agents[position] = self._DeepAgent(
                position, str(self.ckpt_dir / f"{position}.ckpt"))
            log.info("DouZero %s 权重已加载", position)
        return self.agents[position]

    # ---------- 合法动作：完全用 DouZero 自己的实现 ----------
    @staticmethod
    def _legal_moves(hand_codes: list[int], last_codes: list[int]) -> list[list[int]]:
        """照搬 DouZero GameEnv.get_legal_card_play_actions 的逻辑。

        为什么不再自己枚举：牌型识别和「能压过什么」的过滤，DouZero 里
        已经有 move_detector / move_generator / move_selector 三件套，
        自己再写一份只会跟模型的训练口径产生细微差异（比如带牌怎么选），
        那种差异让模型看到的动作表和它训练时的不一样，打分就不准。

        返回的列表里，`[]` 表示「不出」，位置与 DouZero 的 legal_actions 一致。
        """
        from douzero.env import move_detector as md
        from douzero.env import move_selector as ms
        from douzero.env.move_generator import MovesGener

        mg = MovesGener(hand_codes)
        rival_type = md.get_move_type(last_codes)
        rival_move_type = rival_type["type"]
        rival_move_len = rival_type.get("len", 1)
        moves: list[list[int]] = []

        if rival_move_type == md.TYPE_0_PASS:
            moves = mg.gen_moves()
        elif rival_move_type == md.TYPE_1_SINGLE:
            moves = ms.filter_type_1_single(mg.gen_type_1_single(), last_codes)
        elif rival_move_type == md.TYPE_2_PAIR:
            moves = ms.filter_type_2_pair(mg.gen_type_2_pair(), last_codes)
        elif rival_move_type == md.TYPE_3_TRIPLE:
            moves = ms.filter_type_3_triple(mg.gen_type_3_triple(), last_codes)
        elif rival_move_type == md.TYPE_4_BOMB:
            moves = ms.filter_type_4_bomb(
                mg.gen_type_4_bomb() + mg.gen_type_5_king_bomb(), last_codes)
        elif rival_move_type == md.TYPE_5_KING_BOMB:
            moves = []
        elif rival_move_type == md.TYPE_6_3_1:
            moves = ms.filter_type_6_3_1(mg.gen_type_6_3_1(), last_codes)
        elif rival_move_type == md.TYPE_7_3_2:
            moves = ms.filter_type_7_3_2(mg.gen_type_7_3_2(), last_codes)
        elif rival_move_type == md.TYPE_8_SERIAL_SINGLE:
            moves = ms.filter_type_8_serial_single(
                mg.gen_type_8_serial_single(repeat_num=rival_move_len), last_codes)
        elif rival_move_type == md.TYPE_9_SERIAL_PAIR:
            moves = ms.filter_type_9_serial_pair(
                mg.gen_type_9_serial_pair(repeat_num=rival_move_len), last_codes)
        elif rival_move_type == md.TYPE_10_SERIAL_TRIPLE:
            moves = ms.filter_type_10_serial_triple(
                mg.gen_type_10_serial_triple(repeat_num=rival_move_len), last_codes)
        elif rival_move_type == md.TYPE_11_SERIAL_3_1:
            moves = ms.filter_type_11_serial_3_1(
                mg.gen_type_11_serial_3_1(repeat_num=rival_move_len), last_codes)
        elif rival_move_type == md.TYPE_12_SERIAL_3_2:
            moves = ms.filter_type_12_serial_3_2(
                mg.gen_type_12_serial_3_2(repeat_num=rival_move_len), last_codes)
        elif rival_move_type == md.TYPE_13_4_2:
            moves = ms.filter_type_13_4_2(mg.gen_type_13_4_2(), last_codes)
        elif rival_move_type == md.TYPE_14_4_22:
            moves = ms.filter_type_14_4_22(mg.gen_type_14_4_22(), last_codes)

        # 除了「过」「炸弹」「王炸」这几种，炸弹和王炸永远可以加进来
        if rival_move_type not in (md.TYPE_0_PASS, md.TYPE_4_BOMB, md.TYPE_5_KING_BOMB):
            moves = moves + mg.gen_type_4_bomb() + mg.gen_type_5_king_bomb()
        # 有对手出的牌，就永远可以选「不出」
        if last_codes:
            moves = moves + [[]]
        for m in moves:
            m.sort()
        return moves


    # ---------- 局面转换 ----------
    @staticmethod
    def _env(ranks) -> list[int]:
        return cap4([RANK2ENV[r] for r in ranks if r in RANK2ENV])

    def _infoset(self, st: GameState, position: str):
        L = st.landlord_seat
        down = (L + 1) % 3
        up = (L + 2) % 3
        # 上限必须按身份分开：DouZero 用 one_hot[num_cards_left - 1] 编码剩余张数，
        # 农民那张表只有 17 格、地主 20 格。喂进「农民 18 张」会直接
        # IndexError: index 17 is out of bounds for axis 0 with size 17，
        # 然后每帧都退回 PIMC（控制台刷屏就是这么来的）。
        left = {
            "landlord": min(max(1, st.counts[L]), 20),
            "landlord_down": min(max(1, st.counts[down]), 17),
            "landlord_up": min(max(1, st.counts[up]), 17),
        }

        # 这三样必须按真实历史填：DouZero 靠它们算"外面还剩什么"，
        # 给空列表等于告诉它一张牌都没出过，特征全错。
        played = {p: [] for p in POSITIONS}
        last_of = {p: [] for p in POSITIONS}
        seq: list[list[int]] = []
        bombs = 0
        for entry in st.history:
            pos = position_of(L, entry.seat)
            if entry.combo is None:
                seq.append([])          # 过牌也要进序列，LSTM 靠它记节奏
                continue
            codes = self._env(entry.combo.cards)
            played[pos].extend(codes)
            last_of[pos] = codes
            seq.append(codes)
            if entry.combo.is_bomb:
                bombs += 1

        last = st.last_combo()
        if last is not None:
            last_of[position_of(L, st.last_owner() or L)] = self._env(last.cards)

        # played 是逐手累加的，重复记账会让某张牌超过 4 张 -> DouZero 内部 KeyError
        played = {p: cap4(v) for p, v in played.items()}
        last_of = {p: cap4(v) for p, v in last_of.items()}

        # DouZero 的 _action_seq_list2array 里写死了 `.reshape(5, 162)`，
        # 也就是要求历史正好 15 手（15×54=810=5×162）。长度不对就是 ValueError。
        # 这里统一成交上去 15 手，不足的前面补空。
        seq = seq[-15:]
        while len(seq) < 15:
            seq.insert(0, [])

        # 合法动作完全交给 DouZero 自己的 move_generator + move_selector。
        # 之前用自写的 combos_beating，等于让模型看一份它没训练过的动作表。
        hand_codes = self._env(st.my_hand)
        last_codes = self._env(last.cards) if last is not None else []
        legal = self._legal_moves(hand_codes, last_codes)

        # 外面还剩什么。DouZero 的 get_obs 用这个字段算「对手可能拿什么」，
        # 空列表等于告诉它「别的牌全在对手手里、一张都没出过」，
        # 而这跟 num_cards_left_dict 的 15/16 张互相矛盾 —— 模型在这种
        # 自相矛盾的输入下打分必然失真（实测过：自由出牌给「四带二，拆炸弹带大王」）。
        # 记牌器已经把答案直接给了，照填即可。
        other_codes: list[int] = []
        for rank, n in st.unseen().items():
            if rank in RANK2ENV:
                other_codes.extend([RANK2ENV[rank]] * n)
        other_codes = cap4(other_codes)

        info = SimpleNamespace(
            player_position=position,
            player_hand_cards=self._env(st.my_hand),
            num_cards_left_dict=left,
            played_cards=played,
            last_move=self._env(last.cards) if last else [],
            last_move_dict=last_of,
            legal_actions=legal,
            bomb_num=bombs,
            other_hand_cards=other_codes,
            three_landlord_cards=[],
            my_action=[],
            card_play_action_seq=seq,
        )
        return info, legal

    # ---------- 决策 ----------
    @staticmethod
    def _to_combo(codes: list[int]) -> Combo | None:
        """DouZero 的牌面码 -> Combo。空列表表示「不出」。"""
        ranks = [ENV2RANK[c] for c in codes if c in ENV2RANK]
        return detect(ranks) if ranks else None

    def decide(self, st: GameState):
        """返回 (动作, 胜率, 备选列表, 带 Combo 的排序表)。动作 None 表示过。"""
        import numpy as np
        import torch
        from douzero.env.env import get_obs

        position = position_of(st.landlord_seat)
        info, legal = self._infoset(st, position)
        # 动作表顺序必须和 legal_actions 完全一致，模型输出向量才对应得上
        acts: list[Combo | None] = [self._to_combo(codes) for codes in legal]
        labels = ["不出" if combo is None else combo.text() for combo in acts]

        if st.last_combo() is None and len(legal) == 0:
            return None, 0.0, [], []
        if len(legal) == 1:
            # 只有一个合法动作时不用过模型，但**不能一律当「不出」**：
            # 自由出牌、手里只剩一张时，唯一的合法动作就是「出这张」，
            # 返回 None 等于残局永远走不完（自测里 9 个失败点全是这个）。
            only = acts[0]
            label = labels[0]
            return only, 0.5, [(label, 0.5)], [(only, label, 0.5)]

        obs = get_obs(info)
        z = torch.from_numpy(obs["z_batch"]).float()
        x = torch.from_numpy(obs["x_batch"]).float()
        agent = self._agent(position)
        with torch.no_grad():
            values = agent.model.forward(z, x, return_value=True)["values"]
        scores = np.asarray(values).reshape(-1)

        best_i = int(np.argmax(scores))
        best = acts[best_i]
        # 模型输出的是未归一化的 value，实测能到 1.007，直接当胜率显示会变成
        # 「101%」。按最大值整体缩放，既压回 [0,1] 又保住备选之间的相对差距
        # （之前直接逐项 clamp 到 1.0，菜单里六个动作全变成 1.0，等于没信息）。
        scale = max(1.0, float(scores.max()))
        pairs = sorted(zip(acts, labels, [float(s) / scale for s in scores]),
                       key=lambda t: -t[2])
        ranking = [(lb, sc) for _, lb, sc in pairs]
        return best, float(scores[best_i]) / scale, ranking, pairs


def available(root: Path | str | None = None) -> bool:
    base = Path(root) if root else DEFAULT_ROOT
    ckpt = base / "baselines" / "douzero_WP"
    return all((ckpt / f"{p}.ckpt").exists() for p in POSITIONS)
