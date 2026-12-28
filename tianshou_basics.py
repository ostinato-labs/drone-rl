"""强化学习第一课 | 无人机飞到垃圾上方，应该下降还是跳过？

在 drone-rl 目录里运行 conda activate rl 和 python tianshou_basics.py。
也可以在 VS Code 里选 rl 内核，按 # %% 分段执行。使用 Tianshou 0.5.0。
两次实验都从头训练，只在内存中更新参数，不读写项目的权重和日志。
"""

# %%
import numpy as np
import torch
from tianshou.data import Batch, Collector, VectorReplayBuffer
from tianshou.env import DummyVectorEnv
from tianshou.policy import PPOPolicy

from drone_rl.env import DOWN, DROP, GRAB, RETURN, SKIP, UP, DroneCleanupEnv
from drone_rl.evaluate import evaluate
from drone_rl.policy import Actor, Critic


# %% 1. 先自己当一次智能体。环境给你观测，你选一个动作，环境再给你反馈。
def first_step():
    env = DroneCleanupEnv()
    obs, _ = env.reset(seed=20000)  # 开始一局，固定地图和各目标的抓取结果
    # drone 是自身状态，targets 是每个目标的特征，mask 标出哪些动作可以选。
    print("观测形状", {key: value.shape for key, value in obs.items()})
    print("出发时可选的动作", np.flatnonzero(obs["mask"]))

    action = 0  # 飞到 0 号目标上方，整段飞行算一步
    next_obs, reward, terminated, truncated, info = env.step(action)
    print("飞行奖励", round(reward, 4), "到达后可选的动作", np.flatnonzero(next_obs["mask"]))
    print(f"动作 {DOWN} 表示下降，动作 {SKIP} 表示跳过")
    print("是否结束", terminated or truncated, "已投放", info["delivered"])
    env.close()


if __name__ == "__main__":
    first_step()


# %% 2. 下降也扣分，为什么值得做？先猜一猜，再看下面两条轨迹。
# 在这张地图上，0 号是清晰可见的瓶子，4 号是与水草重叠的塑料膜。
# 两次都从目标上方开始计分。为便于比较，只算到这次返航或投放为止。
def try_actions(target, actions):
    env = DroneCleanupEnv()
    env.reset(seed=20000)
    env.step(target)
    rewards = []
    for action in actions:
        _, reward, terminated, truncated, info = env.step(action)
        print(f"  {info['event']:10} {reward:+.4f}")
        rewards.append(reward)
        if terminated or truncated:  # 任务结束或到达时间上限，下一局要先 reset
            break
    env.close()
    return rewards


def discounted_return(rewards, gamma):
    # 从当前决策看，第一笔奖励权重为 1，以后每过一个动作再乘一次 gamma。
    return sum(gamma ** t * reward for t, reward in enumerate(rewards))


if __name__ == "__main__":
    for target in (0, 4):
        print(f"\n目标 {target}，下降并尝试抓取")
        grab = try_actions(target, [DOWN, GRAB, UP, RETURN, DROP])
        print(f"目标 {target}，跳过并空载返航")
        skip = try_actions(target, [SKIP, RETURN])
        for gamma in (0.0, 0.99):
            print(f"γ={gamma:.2f}  下降路线 {discounted_return(grab, gamma):+.4f}"
                  f"  跳过路线 {discounted_return(skip, gamma):+.4f}")


# %% 3. 让策略做选择。以下配置对应 drone_rl/policy.py 的 make_policy。
# Actor 看观测，给 16 个动作分配概率。mask 会把非法动作的概率置零。
# Critic 看相同的观测，估计照当前策略继续做能拿多少折扣回报。
# PPO 用后续奖励和 Critic 的估计计算优势。直观上，表现超出预期的动作
# 会得到提高概率的学习信号。eps_clip 限制大幅改变概率能带来的额外收益。
def make_ppo(action_space, gamma):
    actor, critic = Actor(), Critic()
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=3e-4)
    return PPOPolicy(
        actor, critic, optimizer, torch.distributions.Categorical,
        action_space=action_space, action_scaling=False, deterministic_eval=True,
        discount_factor=gamma, gae_lambda=0.95, eps_clip=0.2,
        ent_coef=0.01, max_grad_norm=0.5, reward_normalization=True,
    )


def above_target(target):
    env = DroneCleanupEnv()
    env.reset(seed=20000)
    obs, *_ = env.step(target)
    env.close()
    return obs


@torch.no_grad()
def one_decision():
    torch.manual_seed(42)
    env = DroneCleanupEnv()
    policy = make_ppo(env.action_space, gamma=0.99)
    env.close()
    # Tianshou 一次处理一批观测。stack 把一条观测打包，mask 的形状变成 (1, 16)。
    batch = Batch(obs=Batch.stack([Batch(above_target(0))]), info={})
    policy.eval()
    result = policy(batch)
    probs = result.dist.probs[0]
    print(f"下降概率 {probs[DOWN]:.1%}，跳过概率 {probs[SKIP]:.1%}")
    print("评估时选概率最大的动作", result.act.item())
    policy.train()
    print("训练时对同一个观测抽样 10 次", [policy(batch).act.item() for _ in range(10)])
    # 抽样只是在做选择。这里没有执行动作，也没有更新参数。


if __name__ == "__main__":
    one_decision()


@torch.no_grad()
def report(policy, update, observations):
    policy.eval()
    probs, _ = policy.actor(observations)
    bottle, film = probs[:, DOWN].tolist()
    # 另用 10 张固定地图，每步选概率最大的动作。整局得分直接加总，不打折。
    scores = evaluate(policy.actor, semantics=True, seeds=range(10000, 10010))
    print(f"{update:>3}   {bottle:>7.1%}   {film:>7.1%}   {scores['reward']:>7.2f}"
          f"   {scores['delivered']:>4.1f}   {scores['tangles']:>4.1f}")


# %% 4. Tianshou 训练循环。先看 collect → update → reset_buffer 这三行。
def train(gamma, updates=16):
    torch.manual_seed(42)
    np.random.seed(42)
    envs = DummyVectorEnv([DroneCleanupEnv] * 8)  # 同时维护 8 局
    try:
        envs.seed(42)
        policy = make_ppo(envs.action_space[0], gamma)
        buffer = VectorReplayBuffer(1024, 8)  # 每个环境单独记录自己的轨迹
        collector = Collector(policy, envs, buffer)
        # 每轮给 Actor 看完全相同的两个观测，比较它对瓶子和薄膜的选择。
        observations = Batch.stack([Batch(above_target(i)) for i in (0, 4)])

        print(f"\nγ={gamma}  前两列概率来自同一张示例地图，后三列为每局平均值")
        print("轮次   瓶子下降   薄膜下降   整局得分   投放   缠绕")
        report(policy, 0, observations)
        for update in range(1, updates + 1):
            policy.train()  # 按概率抽取动作，给不同做法尝试的机会
            collector.collect(n_step=1024)  # 8 个环境合计 1024 步
            policy.update(0, buffer, batch_size=128, repeat=4)
            collector.reset_buffer(keep_statistics=True)
            report(policy, update, observations)
    finally:
        envs.close()


# update 的 0 表示取出全部数据。每次取 128 条做一次梯度更新，整批过 4 遍，
# 所以一轮做 1024 / 128 × 4 = 32 次梯度更新。PPO 在下一轮用新策略重新采样。
# 想看训练数据，可以在 collect 后面加 print(buffer[0].act, buffer[0].rew)。
if __name__ == "__main__":
    torch.set_num_threads(1)
    train(gamma=0.99)


# %% 5. 对照实验。只改 gamma，重新初始化网络，使用相同的训练和验证种子。
# 两种目标的下降奖励都是 -0.0495，跳过都是 -0.1132。若只看眼前，
# 策略能从这两笔奖励中分辨哪种目标更容易缠绕吗？
if __name__ == "__main__":
    train(gamma=0.0)

# 练习：再试 train(gamma=0.5)。比较薄膜下降概率、每局缠绕次数和整局得分。
# 这两个观测只用来检查动作偏好。评价策略要看多局表现，单次成功有运气成分。
