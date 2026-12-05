"""验证本地 DouZero 权重能不能直接跑起来。

权重在 D:\\0临时存放\\DouZero_For_HappyDouDiZhu-master\\baselines，
WP 版（非 resnet）只用真实对局拿得到的信息，可以直接喂。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DZ = Path(r"D:\0临时存放\DouZero_For_HappyDouDiZhu-master")
sys.path.insert(0, str(DZ))

from ddzcore.cards import parse                        # noqa: E402
from ddzcore.gen import combos_beating                 # noqa: E402

RANK2ENV = {0: 3, 1: 4, 2: 5, 3: 6, 4: 7, 5: 8, 6: 9, 7: 10, 8: 11,
            9: 12, 10: 13, 11: 14, 12: 17, 13: 20, 14: 30}
ENV2NAME = {3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9", 10: "10",
            11: "J", 12: "Q", 13: "K", 14: "A", 17: "2", 20: "小王", 30: "大王"}


def to_env(ranks) -> list[int]:
    return [RANK2ENV[r] for r in ranks]


def main() -> int:
    from douzero.evaluation.deep_agent import DeepAgent

    ckpts = {p: DZ / "baselines" / "douzero_WP" / f"{p}.ckpt" for p in
             ("landlord", "landlord_up", "landlord_down")}
    for p, f in ckpts.items():
        print(f"{p:14} {f.name} {'OK' if f.exists() else '缺失'}")
    t0 = time.perf_counter()
    agent = DeepAgent("landlord_down", str(ckpts["landlord_down"]))
    print(f"加载耗时 {time.perf_counter() - t0:.2f}s")

    hand = parse("3 7 10 10 10 J J J Q Q Q Q K A A 2 大王")
    last = parse("6 7 8 9 10")
    from ddzcore.combo import detect
    last_combo = detect(last)
    moves = combos_beating(hand, last_combo)
    acts = [to_env(m.cards) for m in moves]
    print(f"手牌 {len(hand)} 张，能压 {len(acts)} 手")

    infoset = SimpleNamespace(
        player_position="landlord_down",
        player_hand_cards=to_env(hand),
        num_cards_left_dict={"landlord": 15, "landlord_up": 17, "landlord_down": 17},
        played_cards={"landlord": [], "landlord_up": [], "landlord_down": []},
        last_move=to_env(last),
        last_move_dict={"landlord": to_env(last), "landlord_up": [], "landlord_down": []},
        legal_actions=[[]] + acts,
        bomb_num=0,
        three_landlord_cards=[],
        other_hand_cards=[],
        my_action=[],
        card_play_action_seq=[],
    )
    import numpy as np
    import torch
    from douzero.env.env import get_obs

    t0 = time.perf_counter()
    obs = get_obs(infoset)
    z = torch.from_numpy(obs["z_batch"]).float()
    x = torch.from_numpy(obs["x_batch"]).float()
    with torch.no_grad():
        y = agent.model.forward(z, x, return_value=True)["values"].numpy()
    dt = time.perf_counter() - t0
    y = np.asarray(y).reshape(-1)
    order = np.argsort(-y)
    print(f"推理 {dt * 1000:.0f}ms  候选 {len(order)} 个")
    labels = ["不出"] + [" ".join(ENV2NAME[c] for c in sorted(a)) for a in acts]
    for i in order[:5]:
        tag = " ← 选它" if i == order[0] else ""
        print(f"   {labels[i]:18} {float(y[i]):.4f}{tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
