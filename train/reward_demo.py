"""奖励函数最小可运行 demo（教学用，不参与正式训练）

运行:
    python train/reward_demo.py

三部分:
  1. 一个 1D「接近并出拳」小环境 —— 拳击任务的最小骨架
  2. 奖励函数 + 两张奖励表（稀疏 vs 塑形），用 Q-learning 对比学习效果
     —— 这是奖励设计最重要的一课：没有梯度的奖励学不动
  3. 同一个奖励在 HoloMotion 里的真实写法（torch 批量版 + 假环境验证）

第 1、2 部分只用标准库；第 3 部分用 torch（venv 里已有）。
"""

import math
import random
from types import SimpleNamespace

# ----------------------------------------------------------------------
# 1. 最小环境：一条 15 格的直线，对手站在 14 格，你在 0~2 格随机出生。
#    动作: 0=左移 1=右移 2=出拳。只有站在 13 格（够得着）出拳才算命中。
# ----------------------------------------------------------------------
N_CELLS = 15
OPP_POS = 14
HIT_POS = 13
MAX_STEPS = 60
DT = 0.02  # 和 mujoco_env.py 一致: 每步奖励 = weight * fn(env) * 0.02


class TinyBoxingEnv:
    def reset(self):
        self.pos = random.randint(0, 2)
        self.steps = 0
        self.hit = False
        return self.pos

    def step(self, action):
        self.steps += 1
        if action == 0:
            self.pos = max(0, self.pos - 1)
        elif action == 1:
            self.pos = min(HIT_POS, self.pos + 1)  # 不能贴到对手身上
        elif action == 2 and self.pos == HIT_POS:
            self.hit = True
        done = self.hit or self.steps >= MAX_STEPS
        return self.pos, done

    @property
    def dist(self):
        return OPP_POS - self.pos


# ----------------------------------------------------------------------
# 2. 奖励函数：输入环境状态，输出「这一步的原始分」。
#    约定（和你们 rewards.py 一样）：函数只算分数，正负号由权重决定。
# ----------------------------------------------------------------------
def hit_reward(env):
    """命中一次性给分（稀疏奖励）"""
    return 1.0 if env.hit else 0.0


def engagement_reward(env, stand_off=1.0, sigma=2.0):
    """接近塑形：离「打击距离」越近分越高，高斯形状，处处有梯度"""
    return math.exp(-(((env.dist - stand_off) / sigma) ** 2))


def step_cost(env):
    """每步固定成本（幅度），配负权重 = 催促快点结束"""
    return 1.0


# 奖励表 = (名字, 权重, 函数, 参数) —— 与 mujoco_rewards.terms() 完全同构
# 注意 hit 权重是 5 而不是 1：若命中只值 0.02，而站在 13 格每步白拿
# 0.0019 接近分，"贴住不动刷分"的期望收益 0.0019/(1-0.95)=0.038 > 0.02，
# 策略就会选择不打拳。这就是真实项目里要加"速度门控"的原因。
SPARSE = [
    ("hit", 5.0, hit_reward, {}),
]
SHAPED = [
    ("hit", 5.0, hit_reward, {}),
    ("engagement", 0.1, engagement_reward, dict(stand_off=1.0, sigma=2.0)),
    ("step_cost", -0.005, step_cost, {}),
]


def total_reward(env, table):
    """环境每步做的事：加权求和 × dt（mujoco_env.py 第 602 行同款）"""
    return sum(w * fn(env, **p) for _, w, fn, p in table) * DT


def train(table, episodes=600, seed=0):
    """表格 Q-learning：够小的任务上最能看清奖励的作用"""
    random.seed(seed)
    Q = [[0.0] * 3 for _ in range(N_CELLS)]
    eps, alpha, gamma = 0.2, 0.2, 0.95
    env = TinyBoxingEnv()
    hits, lengths = [], []
    for _ in range(episodes):
        s, done = env.reset(), False
        while not done:
            if random.random() < eps:
                a = random.randrange(3)
            else:
                a = max(range(3), key=lambda i: Q[s][i])
            s2, done = env.step(a)
            r = total_reward(env, table)
            target = r if done else r + gamma * max(Q[s2])
            Q[s][a] += alpha * (target - Q[s][a])
            s = s2
        hits.append(env.hit)
        lengths.append(env.steps)
    return hits, lengths, Q


def report(name, hits, lengths):
    first = sum(hits[:100]) / 100
    last = sum(hits[-100:]) / 100
    ok = [l for l, h in zip(lengths[-100:], hits[-100:]) if h]
    avg = sum(ok) / len(ok) if ok else float("nan")
    print(f"{name:8s} 前100局命中率 {first:5.0%} | 后100局命中率 {last:5.0%} "
          f"| 命中平均步数 {avg:4.1f}")


# ----------------------------------------------------------------------
# 3. HoloMotion 真实写法：批量 torch 版 engagement_reward + 假环境。
#    真实函数读 env.scene[name].data.body_pos_w，形状 [num_envs, num_bodies, 3]，
#    返回 [num_envs]。这里只造假环境里奖励函数需要的那几个张量。
# ----------------------------------------------------------------------
def engagement_reward_torch(env, ego="robot_A", stand_off_m=1.05, sigma_m=0.55):
    import torch

    agent = env.scene[ego]
    opp = env.get_opponent(ego)
    torso_i = agent.body_names.index("torso_link")
    opp_i = opp.body_names.index("torso_link")
    delta = (agent.data.body_pos_w[:, torso_i, :2]
             - opp.data.body_pos_w[:, opp_i, :2])
    dist = torch.norm(delta, dim=-1)
    return torch.exp(-torch.square((dist - stand_off_m) / sigma_m))


def make_fake_env(dists):
    import torch

    n = len(dists)
    a_pos = torch.zeros(n, 1, 3)
    b_pos = torch.zeros(n, 1, 3)
    b_pos[:, 0, 0] = dists  # 对手放在 x=d 处，我方在原点
    a = SimpleNamespace(body_names=["torso_link"],
                        data=SimpleNamespace(body_pos_w=a_pos))
    b = SimpleNamespace(body_names=["torso_link"],
                        data=SimpleNamespace(body_pos_w=b_pos))

    class FakeEnv:
        scene = {"robot_A": a, "robot_B": b}

        def get_opponent(self, name):
            return self.scene["robot_B" if name == "robot_A" else "robot_A"]

    return FakeEnv()


def holomotion_demo():
    print("\n--- 第3部分: HoloMotion 写法（torch 批量版）---")
    import torch

    dists = torch.tensor([2.0, 1.5, 1.05, 0.6, 0.2])
    env = make_fake_env(dists)
    scores = engagement_reward_torch(env)
    print("距离(m)  engagement 原始分   ×权重1.2×dt0.02 后每步实得")
    for d, s in zip(dists.tolist(), scores.tolist()):
        print(f"{d:5.2f}    {s:8.4f}            {1.2 * s * DT:.5f}")
    print("""
把这一项接进真实训练只需两步:
  1) holoboxing/training/tasks/combat/mdp/rewards.py 里写函数
     （签名: fn(env, asset_cfg, **params) -> Tensor[num_envs]）
  2) holoboxing/training/envs/mujoco_rewards.py 的 terms() 里加一行:
     ("my_engagement", 1.2, rewards.my_engagement,
      dict(asset_cfg=own, stand_off_m=1.05, sigma_m=0.55)),
  之后用 HOLOBOXING_REWARD_SET 指向的 JSON 调权重/参数，不用改代码。
""")


if __name__ == "__main__":
    print("--- 第1/2部分: 同一个任务，两张奖励表 ---")
    print(f"任务: 从 0~2 格走到 {HIT_POS} 格出拳命中对手，{MAX_STEPS} 步超时\n")
    for name, table in [("稀疏", SPARSE), ("塑形", SHAPED)]:
        hits, lengths, Q = train(table)
        report(name, hits, lengths)
        if name == "塑形":
            arrows = {0: "←", 1: "→", 2: "拳"}
            policy = " ".join(arrows[max(range(3), key=lambda i: Q[s][i])]
                              for s in range(HIT_POS + 1))
            print(f"\n塑形奖励学出的策略（每格最优动作）:\n  位置0→13: {policy}")
    holomotion_demo()