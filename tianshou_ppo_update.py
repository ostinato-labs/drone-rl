"""逐步拆解 Tianshou 0.5.0 的一次 PPO 更新，使用 drone_rl/train.py 的默认配置。

在项目根目录运行 python tianshou_ppo_update.py。先采集一次，分别让天授和
下面的教学实现从相同参数出发，最后逐项核对损失和权重。全程只在内存中运行。
"""
from copy import deepcopy

import numpy as np
import torch
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.env import DummyVectorEnv

from drone_rl.env import DroneCleanupEnv
from drone_rl.policy import make_policy


@torch.no_grad()
def prepare(policy, buffer, row):
    """对应 BasePolicy.update 的采样和 PPOPolicy.process_fn 的预处理。"""
    batch, indices = buffer.sample(0)
    batch.row = np.arange(len(batch))  # 教学标记，打乱后仍能找到同一个动作

    # A2CPolicy._compute_returns 按时间顺序分块，计算更新前的 V(s) 和 V(s')。
    values, next_values = [], []
    for part in batch.split(256, shuffle=False, merge_last=True):
        values.append(policy.critic(part.obs))
        next_values.append(policy.critic(part.obs_next))
    batch.v_s = torch.cat(values).flatten()
    scale = np.sqrt(policy.ret_rms.var + policy._eps)
    v = batch.v_s.numpy() * scale
    next_v = torch.cat(next_values).flatten().numpy() * scale

    # BasePolicy.compute_episodic_return 和 _gae_return 有两种边界。
    # 真终止时，下一状态价值为零。截断和本轮采集末尾仍用下一状态的估计。
    next_v[batch.terminated] = 0
    delta = batch.rew + policy._gamma * next_v - v
    # 三种边界都不能把下一段轨迹的优势接进来。
    end = batch.terminated | batch.truncated | np.isin(indices, buffer.unfinished_index())
    adv = np.empty(len(batch))
    gae = 0.0
    for t in reversed(range(len(batch))):
        if end[t]:
            gae = 0.0
        gae = delta[t] + policy._gamma * policy._lambda * gae
        adv[t] = gae

    # 当前项目启用 reward_normalization。先按旧尺度生成目标，再更新统计量。
    target = v + adv
    batch.returns = torch.as_tensor(target / scale, dtype=batch.v_s.dtype)
    policy.ret_rms.update(target)
    batch.adv = torch.as_tensor(adv, dtype=batch.v_s.dtype)
    batch.act = torch.as_tensor(batch.act, dtype=batch.v_s.dtype)
    # 为采集时实际执行的动作计算旧概率，固定四遍。忽略 forward 额外抽出的动作。
    batch.logp_old = policy(batch).dist.log_prob(batch.act)

    print(f"采样 {len(batch)} 步，只有一个合法动作的有 {(batch.obs.mask.sum(1) == 1).sum()} 步")
    print(f"本轮回报标准差 {scale:.5f}，下轮使用 {np.sqrt(policy.ret_rms.var + policy._eps):.5f}")
    print("行号  事件          奖励       旧 V       TD 误差     原始优势    价值目标(原尺度)")
    for t in range(row, min(row + 5, len(batch))):
        print(f"{t:>4}  {batch.info.event[t]:<10} {batch.rew[t]:>8.4f}  {v[t]:>9.5f}"
              f"  {delta[t]:>10.5f}  {adv[t]:>10.5f}  {target[t]:>10.5f}")
        if end[t]:
            break
    return batch


def update_by_hand(policy, buffer, row=16):
    """展开 PPOPolicy.learn。只保留项目实际走到的分支，适用于离散动作。"""
    batch = prepare(policy, buffer, row)
    results = {"loss": [], "loss/clip": [], "loss/vf": [], "loss/ent": []}
    print(f"\n跟踪第 {row} 号样本（从 0 开始），旧概率 {batch.logp_old[row].exp():.5f}")
    for epoch in range(4):
        for mb in batch.split(128, merge_last=True):  # 每遍重新洗牌
            dist = policy(mb).dist
            a = (mb.adv - mb.adv.mean()) / (mb.adv.std() + policy._eps)
            logp = dist.log_prob(mb.act)
            ratio = (logp - mb.logp_old).exp()
            surr1 = ratio * a
            surr2 = ratio.clamp(1 - policy._eps_clip, 1 + policy._eps_clip) * a
            objective = torch.minimum(surr1, surr2)
            actor_loss = -objective.mean()
            value = policy.critic(mb.obs).flatten()
            value_loss = (mb.returns - value).square().mean()
            entropy = dist.entropy().mean()
            loss = actor_loss + 0.5 * value_loss - 0.01 * entropy

            step = len(results["loss"]) + 1
            if step == 1:
                # 仅用于观察策略项的梯度，autograd.grad 不写入参数的 .grad。
                grads = torch.autograd.grad(actor_loss, policy.actor.parameters(), retain_graph=True)
                actor_norm = torch.sqrt(sum(g.square().sum() for g in grads))
                print(f"首批 ratio 范围 [{ratio.min():.6f}, {ratio.max():.6f}]，"
                      f"策略损失 {actor_loss:.8f}，单独策略项的梯度范数 {actor_norm:.5f}")
                print("遍数  优化步  标准化优势   当前概率   概率比   surr1    surr2    取较小项")
            if row in mb.row:
                i = np.flatnonzero(mb.row == row)[0]
                print(f"{epoch+1:>4}  {step:>5}  {a[i]:>10.5f}  {logp[i].exp():>9.5f}"
                      f"  {ratio[i]:>7.4f}  {surr1[i]:>7.4f}  {surr2[i]:>7.4f}  {objective[i]:>7.4f}")

            policy.optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy._actor_critic.parameters(), 0.5)
            policy.optim.step()
            results["loss"].append(loss.item())
            results["loss/clip"].append(actor_loss.item())
            results["loss/vf"].append(value_loss.item())
            results["loss/ent"].append(entropy.item())
    return results


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    envs = DummyVectorEnv([DroneCleanupEnv] * 8)
    try:
        envs.seed(42)
        policy = make_policy(envs.action_space[0])
        buffer = VectorReplayBuffer(1024, 8)
        collector = Collector(policy, envs, buffer)
        policy.train()
        collector.collect(n_step=1024)

        # 复制策略只为做对照测试。PPO 自己通过 logp_old 保存旧动作概率。
        demo = deepcopy(policy)
        numpy_state, torch_state = np.random.get_state(), torch.get_rng_state()
        expected = policy.update(0, buffer, batch_size=128, repeat=4)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        actual = update_by_hand(demo, buffer)

        print("\n天授返回的四组指标（每次梯度更新各记一个值）")
        for key, values in expected.items():
            assert len(values) == 32
            np.testing.assert_allclose(actual[key], values, atol=1e-6, rtol=1e-5)
            print(f"{key:<10} 首批 {values[0]:>10.6f}    32 批均值 {np.mean(values):>10.6f}")
        torch.testing.assert_close(demo.actor.state_dict(), policy.actor.state_dict())
        torch.testing.assert_close(demo.critic.state_dict(), policy.critic.state_dict())
        print("通过核对，32 步的损失以及最终 Actor、Critic 参数均与天授一致。")
        print(f"update 后 Buffer 仍有 {len(buffer)} 条记录。")
        collector.reset_buffer(keep_statistics=True)
        print(f"reset_buffer 后剩余 {len(buffer)} 条。")
    finally:
        envs.close()


if __name__ == "__main__":
    main()
