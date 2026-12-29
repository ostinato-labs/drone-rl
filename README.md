# drone-rl

单架无人机在城市河道中巡查漂移物、选择抓取方向并返航投放。天授 PPO 负责决策，MuJoCo 用于飞行回放。

[答辩短片 · 42.5 秒](docs/field-trial/presentation.mp4?raw=true) · [城市河道回放](docs/field-trial/urban/four.mp4?raw=true) · [4K 棋盘回放](docs/field-trial/lab/four.mp4?raw=true) · [实验报告与复现命令](FIELD_TRIAL.md)

## 六个语义字段对打捞效果的影响

在相同的抓取前复查规则下，分别训练有语义和无语义的任务策略。每组测试 100 个河道布局、3 个训练种子，每局限时 120 秒、电量 40 单位。六字段来自项目原有的 12 条模拟记录。

| 指标 | 无语义 PPO | 六字段 PPO | 相对变化 |
| --- | ---: | ---: | ---: |
| 抓取缠绕率 ↓ | 23.88% | 5.22% | -78.1% |
| 接触抓取后成功回收的比例 ↑ | 39.98% | 72.78% | +82.0% |
| 每 100 单位电量回收件数 ↑ | 3.52 | 5.32 | +51.2% |
| 每 100 秒回收件数 ↑ | 1.27 | 1.96 | +54.2% |
| 每局回收件数 ↑ | 1.22 | 1.72 | +41.4% |

抓取缠绕率从 23.88% 降到 5.22%，下降 18.66 个百分点。单独比较寻路时，四组共用六字段任务策略，PPO 和 Theta* 平均每局分别回收 1.72 件和 1.70 件。

[四路规划对比图](docs/field-trial/planners.png) · [语义消融图](docs/field-trial/ablation.png) · [全部指标](docs/field-trial/metrics.csv) · [3,000 局原始记录](docs/field-trial/missions.csv)

本次评测结果保存在 `docs/field-trial/`。本地训练权重及新运行结果写入 `runs/`，不随仓库发布。以下章节记录早期实验，各自的训练条件见对应说明。

## 去掉手工初始化后，PPO 学到了什么

- `runs/active/neutral/comparison/` 包含实验报告 `report.md`、行为对照图 `behavior.png`、四指标图 `comparison.png`、训练曲线 `training.png`、配对区间 `paired.csv`。

三个训练种子各测试相同的 100 个城市河道布局。单机、120 秒、40 单位模拟电量、原有 12 个 mock 和 Theta* 航段控制全部固定。旧版手工打分单独运行就达到 1.72 件 / 局。两种去偏重训在相同选轮规则下均约为 1.67 件 / 局。

| 主动任务策略 | 初始件 / 局 | 训练后件 / 局 | 初始缠绕率 | 训练后缠绕率 | 抓取决策中已复查该目标的比例（训练后） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 旧版手工偏好 | 1.71 | 1.81 | 5.92% | 5.86% | 94.84% |
| 清零手工权重，保留随机网络 | 0.34 | 1.67 | 29.70% | 15.25% | 1.81% |
| 手工权重和输出层同时清零 | 0.88 | 1.67 | 21.66% | 14.56% | 3.03% |

相同复查权限下，六字段组相对移除语义重训组每局多回收 0.20 件，缠绕率低 8.51 个百分点。主动策略能按已知外露边缘选方向，但禁用复查后每局回收量几乎不变。当前证据支持语义筛选和方向选择，主动获取信息的收益尚未体现。

### 复现去偏实验

保留旧版三个主动模型及其训练日志，缺少时先运行后文旧版复现命令。新训练默认将可训练的手工打分支路清零。加 `--uniform-init` 让全部合法动作起始等概率。训练前、验证集最优和最后一轮分别保存为 `initial.pt`、`best.pt`、`last.pt`。新权重按种子分开写入 `runs/active/neutral` 和 `runs/active/uniform`，不会替换旧版模型。

```bash
conda activate rl
for seed in 42 43 44; do
  for policy in active active_blind passive blind; do
    python -m drone_rl.active.train --variant "$policy" --seed "$seed" --updates 64 --steps 768
  done
  python -m drone_rl.active.train --uniform-init --variant active --seed "$seed" --updates 64 --steps 768
done
python -m drone_rl.active.learning --workers 3
python -m drone_rl.active.learning_charts
python -m drone_rl.active.replay --checkpoint runs/active/neutral/42/active/best.pt --seed 40000 --check
python -m unittest discover -s tests -q
```

## 动态河道的主动感知与打捞（旧版手工偏好）

- `runs/active/replay/` 包含 MuJoCo 回放 `flight.mp4`、六字段画面 `observation.png`。
- `runs/active/comparison/` 包含四指标图 `four_metrics.png`、消融对照 `ablations.png`、预算对比 `budget_comparison.png`、完整报告 `report.md`。

### 实验结论

训练种子 42，主预算 120 秒和 40 单位模拟电量。每种方法使用 100 个相同布局，物品初始位置、朝向、漂流过程、每个物品的抓取随机数配对。表内采用整组实际总数计算比率。时间和电量任一用尽就结束。回收量只计带回基地并完成投放的物品。

| 上层决策 | 件 / 100 电量 ↑ | 件 / 局 ↑ | 抓取缠绕率 ↓ | 航段到达率 ↑ |
| --- | ---: | ---: | ---: | ---: |
| 最近优先 + A* | 3.39 | 1.27 | 21.91% | 99.92% |
| 最近优先 + Theta* | 3.89 | 1.48 | 22.83% | 100.00% |
| 六字段加权贪心 | 4.05 | 1.57 | 19.19% | 99.84% |
| 两步滚动规划 MPC | 4.19 | 1.62 | 18.79% | 99.92% |
| 无语义 PPO | 4.11 | 1.55 | 22.31% | 100.00% |
| 被动感知 PPO | 4.45 | 1.70 | 17.26% | 100.00% |
| 主动感知 PPO | 4.77 | 1.83 | 6.90% | 100.00% |

- 主动组抓取 261 次、缠绕 18 次、完成 183 件投放。被动组抓取 365 次、缠绕 63 次、完成 170 件投放。主动组每局平均复查 4.99 次。模型主动减少低收益尝试，代价是花时间观察，平均发现的物品从 7.54 个降到 6.98 个。
- 主动组相对被动组的缠绕率降低 10.36 个百分点，按布局配对重采样的 95% 区间为降低 6.40–14.37 个百分点。平均每局多 0.13 件，区间为 −0.04 至 +0.29 件。三个训练种子的主动组缠绕率均低于相应被动组。
- 同一主动模型关闭复查后，缠绕率为 16.09%，回收量为 1.63 件 / 局。保留可训练的初始动作偏好、尚未训练的模型已达到 1.75 件 / 局和 5.67% 缠绕率。现有证据主要支持主动复查与方向信息的价值，训练相对该先验带来的额外收益仍需验证。主动策略和被动策略的差异包含额外观察机会与信息量。
- 航段包括巡查、前往复查点、进入接近位置、末段拦截和返航。到达只检验导航终点。到达后漂浮物可能已漂走，未够到的目标另计 `lost`，不进入已接触物品的抓取分母。另见逐局动作记录（`runs/active/comparison/episodes.csv`）、训练种子复验（`runs/active/comparison/replicas.csv`）和配对区间（`runs/active/comparison/paired.csv`）。

### 任务与信息边界

1. **探索与记忆**。障碍物地图已知，10 个物品的初始位置未知。相机地面半径 14 m，桥面和树冠遮挡部分视场。控制器只接收当前可用选项与历史观测摘要，保留最近可见位置、时间、局部流速、覆盖情况和复查记忆。9 个巡查位置各可选择一次。
2. **主动感知**。复用 `semantics.MOCKS` 的 12 个物品模板，不调用真实 VLM。远处只显示类别，进入 5 m 范围可见已有六字段。主动复查要飞到预测观察点，再花 2.6 秒获取模拟多视角观测。在有效距离和视线内，若模板有外露边缘，才会揭示哪侧可见。朝向是仿真假设，现有二值字段本身不含方位。每个目标至多一次复查、一次拦截尝试。
3. **漂移与拦截**。水流随时间、横向位置与桥区断面变化，目标在下游边界停留。环境用固定时刻的流线轨迹插值，控制器只按上次可见位置和流速外推。接近后重新定位，预测末段飞行、下降和抓取期间的位移。关闭末段提前量时直接飞向上次测得的位置。拦截计算由运动模型完成。
4. **方向与风险**。PPO 选择调查河段、复查对象、目标及东、北、西、南接近侧，或返航结束。成功抓起一件后强制返航投放。对有外露边缘的物品，正面、侧向和背向接近分别保留原成功率的 100%、70%、38%，损失概率中的 26% 转为额外缠绕概率。按最终实际接近方向结算。缠绕增加 6 秒脱困时间。该模型用于检验方向信息的价值，未经实机标定。
5. **飞行与能耗**。新版使用已知地图的 Theta* 或八邻域 A*、障碍物包络及连续线段净空检查。按载荷、加减速、转向停留、相对风速和悬停功率推进任务。硬预算由实际仿真耗时与累计耗电截断。MuJoCo 用四旋翼控制器独立跟踪轨迹并检查接触。漂流、抓具与落物是简化模型，批量训练没有使用流固耦合、实测电池或真实抓取物理。

`schema.py` 定义 60 个动作。0–8 为巡查，9–18 为复查，19–58 为 10 个目标各四侧，59 为返航结束。每个选项有 43 维特征，状态摘要 12 维。天授 PPO 为各合法选项共享打分网络。旧版用 `--action-prior` 初始化距离、动作类型、外露边缘和返航成本的可训练权重。方向偏好来自观测。规则基线和 MPC 只读同样的公开张量，MPC 用启发式成功率与两步预测，每步重新决策。

任务奖励为 `10 × 投放 − 0.08 × 耗电 − 0.01 × 秒数 − 4 × 缠绕 − 5 × 规划阻塞 − 5 × 资源用尽时未归或仍带载 − 违规动作`，保留碰撞成本 15。几何规划在执行前检查净空，MuJoCo 的接触次数独立记录，不回写训练奖励。没有额外的探索、复查或发现奖励。

### 复现旧版主动感知实验

已安装下文列出的依赖后，在项目根目录运行。现有权重可直接用于回放。视频需要 FFmpeg、MuJoCo 图形上下文和中文字体。只检查飞行跟踪时可使用 `--check`。

```bash
conda activate rl
python -m drone_rl.active.replay --seed 40000 --check
python -m drone_rl.active.replay --seed 40000 --video runs/active/replay/flight.mp4
python -m drone_rl.active.replay --seed 40000 --at 53 --snapshot runs/active/replay/observation.png
```

训练 3 种策略，每种 3 个独立训练种子，每次 64 轮，每轮采样 768 次高层决策。每 4 轮在固定布局 31000–31015 按平均任务回报选取最优更新后模型。默认训练输出会更新对应权重，可用 `--out` 指定其他目录。

```bash
for policy in blind passive active; do
  python -m drone_rl.active.train --action-prior --variant "$policy" --seed 42 --updates 64 --steps 768
  for seed in 43 44; do
    python -m drone_rl.active.train --action-prior --variant "$policy" --seed "$seed" --updates 64 --steps 768 --out "runs/active/replicas/$seed/$policy"
  done
done
python -m drone_rl.active.benchmark --workers 4 --replicas 43 44
python -m drone_rl.active.charts
python -m unittest discover -s tests -q
```

评测布局为 40000–40099。四组预算、七种决策方法合计 2800 局，主预算另有 400 局消融和 600 局训练种子复验。默认评测只需训练种子 42 的三个权重，使用上面的 `--replicas 43 44` 可复现完整 3800 局。输出目录为 `runs/active/comparison`。旧实验采用静态目标、不同飞行模型和任务边界，指标不能直接跨环境比较。

## 原有静态目标实验

单架无人机从固定回收点出发，在有限电量和时间内，尽可能多地把水面垃圾带回并投放。天授 PPO 决定目标和打捞动作，CrowdNav 的 CrowdSim 推进单架无人机的水平飞行。每局包含 10 个静态漂浮物和一个回收点，可选择默认三障碍场景或城市河道。高度与打捞环节由 Gymnasium 2.5D 环境处理。

## 航点 PPO 的限时限电训练与四算法对比

这组实验只更换航点规划器。所有方法共用已训练的六字段任务 PPO、已有 mock、城市河道、上下行操作和 ORCA 跟踪器。每种方法面对相同的 100 个布局，种子 20000–20099，同一目标的抓取抽样也相同。上层策略会根据实际剩余时间和电量重新决策，因此目标序列允许分化。

- `runs/budget/route-comparison/` 包含四指标图 `four_metrics.png`、预算曲线 `budget_sweeps.png`、八组预算报告 `report.md`、逐局明细 `episodes.csv`、未到达航段 `failures.csv`。
- `runs/budget/route-comparison/replay-20008/` 包含四画面同步回放 `routes.mp4`。

### 主实验结果

每局上限 120 秒，初始模拟电量 40 单位。回收量仅统计带回并完成投放的物品。耗电效率、缠绕率和到达率都按全组总数计算。到达率包含返航和中断航段，缠绕率分母是已完成的抓取次数。

| 航点规划器 | 件 / 100 单位电量 ↑ | 限时件 / 局 ↑ | 缠绕率 ↓ | 航段到达率 ↑ |
| --- | ---: | ---: | ---: | ---: |
| A*（八邻域） | 9.19 | 3.40 | 4.93% | 99.76% |
| Dijkstra（八邻域） | 9.42 | 3.50 | 5.66% | 99.52% |
| Theta* | 9.93 | 3.70 | 4.97% | 99.89% |
| 六字段航点 PPO | 9.53 | 3.38 | 5.21% | 98.27% |
| 去语义航点 PPO | 9.64 | 3.50 | 5.54% | 99.16% |
| 重训前的航点 PPO | 9.36 | 3.38 | 5.41% | 98.54% |

- 新版与原航点 PPO 都完成 338 件投放，实际总耗电从 3610.30 降到 3546.46。新版到达 794 / 808 段。10 段在跨越架空线区域时用尽 8 步航点上限，4 段在带载返航中耗尽电量。主实验中 Theta* 的回收效率、限时投放和到达率最高。
- 去语义对照屏蔽航点网络里的类别等语义信息，保留几何、交叠长度、资源、奖励及上层输入。保持目标、位置和预算不变，轮换沿途其余九个物品的字段，六字段航点 PPO 改变了 164 / 1000 条规划路径，去语义组为 0 / 1000。见交换前后的航点（`runs/budget/route-comparison/swaps.csv`）。本次语义输入改变了航点选择，尚未带来稳定的任务收益。
- 只有实际抓取会触发 mock 缠绕。飞越语义区域的暴露代价只用于训练，飞行路线通过剩余资源和后续目标选择间接影响缠绕率。全部批量结果来自 CrowdSim 环境。MuJoCo 视频复现其中一局的四次单机飞行，模拟电量没有标定到瓦时。

### 航点如何训练

1. 两组都从原城市航点模型 `runs/urban/route-ppo/best.pt` 初始化。新增输入的初始权重为零。固定上层模型 `runs/budget/semantic/best.pt`，由天授 PPO 直接从 193 个候选点中选择下一航点，最多 8 步。推理不调用网格搜索补路。
2. 每个候选点共 88 维，包括 8 维几何，两段各 22 维的沿途六字段编码，22 维目标或所携物品编码，另有 14 维预算、载荷、步数和交叠特征。六字段依次为类别、可见度、植被关系、缠绕迹象、外露边缘和近结构标记。策略看不到隐藏抓取概率或随机数。
3. 航段起点使用实际剩余资源。段内按最高巡航速度、0.25 秒跟踪步长估算飞行开销，预留必要操作和直线返航的最低成本。存在可保留余量的候选时屏蔽其余候选。若均不足，优先保留可到达当前终点的候选。估算不保证实际可达，执行仍按 ORCA 跟踪时间和载荷扣费，在任一预算用尽时停止。
4. 一局包含多次起降和回收。选完一段航点后，环境执行该段和随后的任务动作。投放、缠绕、碰撞、阻塞、耗时、耗电按下文任务奖励回传。每次选点再扣 `0.14 × 额外绕行米数 + 0.12 × 该段加权暴露米数 + 0.05`，航段因资源不足中断再扣 3 分。评测统一用任务奖励，四项指标直接从执行记录计算。
5. 每组 16 个并行环境、48 轮、每轮 1024 个航点动作，训练布局从种子 1000000 以上抽样。每 4 轮在 30000–30031 的 32 局验证，其中 16 局用主预算，另 16 局遍历八种预算两次。按平均任务回报选取更新后的最佳权重，六字段组为第 4 轮，去语义组为第 12 轮。训练随机种子为 42。

### 复现与回放

使用下文已有任务与城市航点权重，在项目根目录运行。两次训练分别写入 `runs/budget/route-ppo` 和 `runs/budget/route-blind`。若已有权重，可直接从评测命令开始。

```bash
conda activate rl
python -m drone_rl.train_route --scene urban --budgeted --updates 48 --lr 0.0007
python -m drone_rl.train_route --scene urban --budgeted --updates 48 --lr 0.0007 --no-semantics
python -m drone_rl.route_benchmark --workers 4
python -m drone_rl.budget_charts --dir runs/budget/route-comparison
python -m drone_rl.mj_compare --scene urban --budgeted --seed 20008 --video
python -m drone_rl.mujoco_demo --scene urban --budgeted --planner ppo --seed 20008 --check
```

`route_benchmark` 默认完成 8 种预算 × 6 种方法 × 100 个布局，输出到 `runs/budget/route-comparison`。如只测主预算，追加 `--time-limit 120 --energy-limit 40` 即可，结果写入 `runs/budget/route-single`。命令行可选 `--episodes`、`--seed` 和 `--out`。在 macOS 使用 `mjpython` 并去掉 `--check` 可打开原生窗口。四画面视频用 4 倍速同步播放，每组结束后保留末帧。

## 任务层的限时限电打捞与四项指标（原航点模型）

主对照采用 **120 秒、40 单位模拟电量**。每组在同一条城市河道上跑 20 局，种子 20000–20019。各方法共享同一布局、已有六字段 mock 和每个漂浮物的抓取随机数。Gymnasium 与 CrowdSim 负责批量评测，MuJoCo 用于三维回放和接触检查。

- `runs/budget/comparison/` 包含四指标对比图 `four_metrics.png`、预算变化曲线 `budget_sweeps.png`、带实时指标的回放 `flight.mp4`、完整报告 `report.md`、逐局明细 `episodes.csv`。

| 指标 | 统计口径 | 无语义 PPO + Theta* | 六字段 PPO + Theta* | 六字段 PPO + 航点 PPO |
| --- | --- | ---: | ---: | ---: |
| 单位能耗回收量 ↑ | 总投放数 × 100 / 总耗电 | 8.85 | 9.53 | 8.94 |
| 限时回收量 ↑ | 预算内投放件数 / 总局数 | 3.20 | 3.55 | 3.20 |
| 抓取缠绕率 ↓ | 缠绕次数 / 已完成抓取次数 | 14.78% | 2.25% | 2.47% |
| 路径到达率 ↑ | 成功到达航段 / 发起航段 | 100.00% | 100.00% | 98.74% |

单位能耗按 100 单位模拟电量折算，电量没有换算成瓦时。抓起后未能返航投放的物品不计入回收量。航段包括去程和返航，排除零距离动作，计入中断和预算耗尽的未完成航段。各项比率按全组总数计算，分母为零时显示「—」。

固定 Theta* 可以观察语义对任务选择的影响。这批布局中，六字段模型共投放 71 件，无语义模型投放 64 件。只使用缠绕迹象的规则投放 70 件，缠绕 5 次，六字段模型缠绕 2 次。再切换到原有城市航点 PPO，可观察直接规划航点时的任务表现。不同任务策略可能选中不同航段，到达率反映各自实际执行的航段。

### 预算和奖励

- 选目标前和下降前，以直线往返加必要操作时间估算完成投放的最低开销，屏蔽必然超预算的动作。绕障增加的时间按实际执行扣除。无人机空载和带载每秒分别消耗 0.33 和 0.40 单位电量。时间或电量耗尽就结束任务，恰好在边界完成的投放有效。
- 观测用剩余时间除以 300、剩余电量除以 100，保持不同预算的输入尺度一致。可设时间范围为 (0, 300] 秒，电量范围为 (0, 100]。
- 每步奖励为 `10 × 投放 − 0.08 × 耗电 − 0.01 × 用时秒数 − 4 × 缠绕 − 15 × 碰撞 − 5 × 规划中断 − 1 × 违规动作`。各事件按当步是否发生取 0 或 1。训练可用 `--w-delivery`、`--w-energy`、`--w-time`、`--w-tangle`、`--w-collision`、`--w-blocked` 调整权重。横向比较统一使用默认权重，逐局 CSV 保留各项贡献。

### 复现实验

在已有项目依赖和原任务、城市航点权重的环境下运行。两组天授任务 PPO 均使用 Theta* 执行航段，训练 48 轮，每轮 1024 步。默认每局抽取一种预算。除主对照外，固定电量 100，测试 60、120、180、300 秒，固定时间 300 秒，测试 20、40、60、100 单位电量。两组扫描共用一个端点。每 4 轮在固定的 32 局上验证，按平均奖励选取最佳权重。完整评测为 8 种预算 × 9 种策略组合 × 20 个布局。

```bash
conda activate rl
python -m drone_rl.train --budgeted --updates 48
python -m drone_rl.train --budgeted --updates 48 --no-semantics
python -m drone_rl.budget_compare
python -m pip install -r requirements-charts.txt
python -m drone_rl.budget_charts
```

权重分别保存在 `runs/budget/semantic` 和 `runs/budget/blind`，重复训练会更新对应目录。对比脚本还会读取 `runs/crowdnav/best.pt` 和 `runs/urban/route-ppo/best.pt`。制图需要苹方、思源黑体对应的 Noto Sans CJK SC 或其他受支持的中文字体，输出 16:9 PNG 和 SVG。

只评测一组预算可运行下面两条命令。训练加同样的时间和电量参数即可固定预算，另设 `--out` 可保留多预算权重。

```bash
python -m drone_rl.budget_compare --time-limit 120 --energy-limit 40
python -m drone_rl.budget_charts --dir runs/budget/single
```

用种子 20012 检查整局，或在 macOS 打开原生窗口。加 `--kpi` 可在城市河道整局视频和截图上显示当时的四项指标。该局使用航点 PPO，共投放 3 件，耗电 35.81 单位，7 个航段全部到达。换用 `--planner theta` 可回放相同布局下的 Theta* 组合。

```bash
python -m drone_rl.mujoco_demo --scene urban --budgeted --planner ppo --route-checkpoint runs/urban/route-ppo/best.pt --seed 20012 --check
mjpython -m drone_rl.mujoco_demo --scene urban --budgeted --planner ppo --route-checkpoint runs/urban/route-ppo/best.pt --seed 20012
python -m drone_rl.mujoco_demo --scene urban --budgeted --planner ppo --route-checkpoint runs/urban/route-ppo/best.pt --seed 20012 --camera tour --speed 4 --kpi --video runs/budget/comparison/flight.mp4
```

## 城市河道仿真

在项目根目录运行。macOS 使用 `mjpython` 打开 MuJoCo 原生窗口，其他系统使用 `python`。现有 `rl` 环境可直接回放。首次搭建时先按下文安装依赖并训练所需权重。

```bash
conda activate rl
mjpython -m drone_rl.mujoco_demo --scene urban --planner ppo --seed 20012 --target 8
```

蓝绿色虚线表示剩余规划路径，黄色实线来自 MuJoCo 记录的机体位置。按 V 在航线、近距离跟拍、俯视和河道全景之间切换，L 开关航线，空格暂停。原有 `lab` 和 `river` 保留。去掉 `--target 8` 可运行完整打捞任务。若只需检查场景，可用 `--planner theta --target 8`，无需模型。

- 河面宽 38 m。两岸有防洪墙、步道、道路、街树和建筑。桥面上方的拱肋、吊杆和桥头门架限制横向通道。三根架空线跨河 44 m，河心最低处 7.45 m。七株探向河面的树冠进一步压缩岸侧通道。
- `drone_rl/urban.py` 定义位置、高度与避障范围。四种规划器在 8 m 定高巡航层共享 15 个保守圆形包络，飞行中心限制在 x = 3–37 m、y = 1–49 m。无人机从桥面与拱顶之间穿行，在岸侧从电线下方通过。下降到 0.5 m 取物前，目标采样已排除桥面、线缆、树冠和回收平台占用的区域。
- `drone_rl/mj_urban.py` 构建 MuJoCo 原生三维场景。桥体、线缆和临水树冠参与碰撞检测。街景与远桥仅用于显示。航线和全景镜头把远处的机体放大 4.2 倍以方便观察，跟拍与碰撞模型保持原比例。水面和挂取动作沿用原有视觉模拟，不计算水动力与载荷。
- 城市版航点 PPO 对 193 个候选点评分，复用同一套六字段 mock。训练和评测固定河道几何，种子改变漂浮物的位置与字段分配。城市结果写入 `runs/urban/`，原有权重保持不变。

### 回放与复现

```bash
# 原生全景与航迹截图
python -m drone_rl.mujoco_demo --scene urban --planner ppo --seed 20012 --target 8 --camera canal --at 4 --snapshot runs/urban/river.png
python -m drone_rl.mujoco_demo --scene urban --planner ppo --seed 20012 --target 8 --at 8.5 --snapshot runs/urban/route.png

# 完整任务中的一次塑料瓶回收，自动切换全景、跟拍与航迹视角
python -m drone_rl.mujoco_demo --scene urban --planner ppo --seed 20012 --camera tour --at 26.75 --duration 36 --speed 2 --video runs/urban/flight.mp4

# 四路同步回放与批量评测
python -m drone_rl.mj_compare --scene urban --seed 20012 --target 8 --route-checkpoint runs/urban/route-ppo/best.pt --video
python -m drone_rl.route_compare --scene urban --episodes 20 --physics 1
python -m drone_rl.route_compare --scene urban --episodes 20 --checkpoint runs/route-ppo/best.pt --out runs/urban/transfer

# 从头训练城市版航点 PPO。另存实验时加 --out 指定目录。
python -m drone_rl.train_route --scene urban --updates 64
```

`--planner ppo` 在城市河道默认读取 `runs/urban/route-ppo/best.pt`。使用 `--route-checkpoint` 可以切换到原有航点模型。完整任务另用 `runs/crowdnav/best.pt` 选择目标。四分屏分别独立运行 A*、Dijkstra、Theta* 与 PPO，每次只飞一架无人机。详见城市河道评测报告（`runs/urban/route-compare/report.md`）。

本次城市训练运行 64 轮，按验证集综合代价选中第 62 轮。固定同一条河道，在种子 20000–20019 的 20 组目标布局上各测 10 个航段。原权重（`runs/urban/transfer/report.md`）到达 142/200，城市权重到达 195/200，5 段规划中断。A*、Dijkstra、Theta* 均到达 200/200。各报告的航程均值只统计各自共同成功的航段。首组布局的 40 次 MuJoCo 回放均无机体接触。

## 六字段 PPO 直接规划航点

独立的天授 PPO 在 `DroneWaypoints-v0` 中逐步选择下一个航点。原有任务模型负责选垃圾、下降和返航，两个模型可单独使用或组合。做固定航段对比时，直接指定目标编号，跳过任务模型。保留原有训练命令、默认规划器和旧权重。

### 训练和复现实验

在仓库根目录运行。已有权重时可直接执行后两条 Python 命令。

```bash
conda activate rl
python -m drone_rl.train_route
python -m drone_rl.train_route --no-semantics
python -m drone_rl.route_compare --episodes 100 --geometry runs/route-geometry/best.pt --physics 5
python -m drone_rl.mj_compare --route-checkpoint runs/route-ppo/best.pt --seed 20002 --target 6 --video
```

- `runs/route-ppo/` 和 `runs/route-geometry/` 分别保存六字段和去语义模型。各自包含 `metrics.csv`、验证集最佳权重 `best.pt` 和末轮权重 `last.pt`。指定 `--out` 可保留其他实验。
- `runs/route-compare/report.md` 汇总实验结果。`legs.csv` 保存每段的原始航点和跟踪指标，`missions.csv` 记录完整打捞，`swaps.csv` 记录固定位置交换语义后的选点变化。`physics.csv` 是额外的 MuJoCo 动力学检查。
- `routes.png` 和 `routes.mp4` 为固定机位四路同步回放。黄色实线是 MuJoCo 已飞轨迹，青色虚线是剩余航线，红圈表示有语义代价的区域，颜色越深权重越大。底部显示整段 CrowdSim 水平航程、加权暴露和仿真耗时。省略 `--video` 只导出图片。
- 省略 `--geometry` 只比较 PPO、八邻域 A*、八邻域 Dijkstra 和 Theta*。省略 `--physics` 可以只做批量 CrowdSim 测试，无需 MuJoCo。带 `--physics 5` 时取前 5 张地图的全部 10 个目标和四种主要方法，做 200 次独立回放。

### 在 MuJoCo 中查看单条航线

```bash
mjpython -m drone_rl.mujoco_demo --planner ppo --seed 20002 --target 6
mjpython -m drone_rl.mujoco_demo --planner theta --seed 20002 --target 6
mjpython -m drone_rl.mujoco_demo --policy nearest --planner ppo --seed 20002
mjpython -m drone_rl.mujoco_demo --policy ppo --planner ppo --seed 20002
```

macOS 打开原生窗口使用 `mjpython`。在终端检查时用 `python` 并加上 `--check`。前两条命令单独比较航段，第三条使用最近优先选点和 PPO 航点规划。最后一条同时加载任务 PPO 与航点 PPO。任务模型由位置参数指定，默认为 `runs/crowdnav/best.pt`。航点模型由 `--route-checkpoint` 指定，默认为 `runs/route-ppo/best.pt`。

### PPO 如何选择航点

默认三障碍场景的每个动作对应 49 个候选点之一，包括终点、三个桥墩周围各 12 个点、起终点连线两侧共 12 个偏移点。模型给每个候选点打分。掩码排除越界、重访、原地停留和净空不足的连线。净空按完整线段计算，机体半径 0.48 m，额外裕度 0.35 m。每段上限 8 步，耗尽步数或没有可用动作会计入失败。生成航点时不调用 A*、Dijkstra、Theta* 或路径简化。选好航点后，四种方法统一通过 ORCA 跟踪。

每个候选点的输入为 52 维。8 维几何特征包括航段长度、终点距离、绕行增量、是否为终点、到终点的可见性、两段净空和当前到终点距离。另两组各 22 维，分别统计当前点到候选点、候选点到终点的直线穿过各区域的长度，乘以对应六字段的独热向量后求和。去语义模型保留各段与区域相交的总长度，屏蔽具体字段取值。两者奖励相同。两组模型都不读取隐藏抓取概率、缠绕概率和随机数。

### 六字段的模拟含义

六个字段描述物体外观及邻近环境。为了检验它们能否影响绕行，这里设置一项软代价。除航段起终点外，每个原始垃圾位置周围 4 m 为一个静态参考区。以下条件每命中一项增加 1/6 的权重。没有添加新语义样例，沿用 `semantics.py` 的 12 条内存 mock。

| 字段 | 触发值 |
| --- | --- |
| category | polythene 或 wrapper |
| visibility | poor |
| vegetation | touching 或 overlap |
| wrap_sign | visible |
| exposed_edge | no |
| near_structure | yes |

加权暴露为航线穿过各参考区的长度与权重乘积之和，重叠部分分别累加。该量表达模拟的绕行偏好，单位为加权米。它不能用来估算实际飞行危险、缠绕率或抓取成功率。地图桥墩仍然是独立的硬障碍。

单步奖励为 `(向终点缩短的距离 − 航段长度 − 2 × 加权暴露) / 5 − 0.05`。到达额外加 4，超步数或无路可走扣 6。训练采用天授 0.5 PPO，16 个环境，每轮采样 1,024 步，共 48 轮，批量 128，每轮更新 4 遍。训练地图种子从 1,000,000 起随机抽取，验证用 10000–10009，测试用 20000–20099。每轮验证 100 个航段，按平均航程加两倍加权暴露选权重，未到达的航段在验证时额外计 100 m 代价。

三种传统基线只按几何距离搜索。A* 和 Dijkstra 禁止斜穿阻塞角，Theta* 在松弛相邻节点时尝试直接连接当前节点的父节点。批量结果先统计全部航段的到达率和碰撞数，再按所有方法共同成功的航段计算均值。完整打捞对比固定最近优先，保留提前结束的任务。几何不变的语义交换测试把九个非目标的字段整体循环平移一位，只检查网络是否改变航点。

## 运行原有任务模型

在仓库根目录运行。当前 Mac 的 Conda 环境 `rl` 已安装所需依赖，可以直接使用。

```bash
conda activate rl
python -m drone_rl.train
python -m drone_rl.evaluate runs/crowdnav/best.pt --episodes 100
python -m drone_rl.evaluate runs/crowdnav/best.pt --replay --seed 20000
```

回放中的橙色圆点是待回收目标，蓝圈是本次目标，灰色斜纹圆是固定障碍，H 是回收点。蓝色实线是当前已飞航迹，蓝色点线是剩余航线。侧栏显示当前目标的六个 mock 字段。空格暂停，左右键快进或回退 5 秒，可拖动进度条、点击右下角倍速切换 1、2、4、8、16 倍速，Esc 退出。

可用 `python -m drone_rl.evaluate runs/crowdnav/best.pt --at 34 --snapshot preview.png` 离线导出第 34 秒的画面。

### 其他机器安装

使用 Python 3.11、Git、CMake 和 C++ 编译器。先装天授 0.5.0 和构建工具，再从固定提交构建 Python-RVO2。中文显示需要冬青黑体、苹方、微软雅黑或 Noto Sans CJK SC。

```bash
python -m pip install -r requirements.txt
CMAKE_POLICY_VERSION_MINIMUM=3.5 python -m pip install --no-build-isolation -r requirements-rvo2.txt
```

### 训练与测试

默认 CPU 训练，8 个向量环境，每次采样 1024 步，更新 32 轮，每批 128 条，每轮重复优化 4 次。只想检查流程时可以缩短训练并指定单独的目录。

```bash
python -m drone_rl.train --updates 2 --steps 256 --out runs/smoke
python -m unittest discover -s tests -v
```

每次训练会更新输出目录的 `metrics.csv`、`best.pt` 和 `last.pt`。如需保留不同轮次的实验，使用不同的 `--out`。权重文件仅含推理用 Actor 和配置摘要。按 10 个固定验证场景（种子 10000–10009）的平均回报选取 best。评估默认从种子 20000 开始，同时运行最近目标规则，输出每局的平均投放数、抓取次数、缠绕次数、累计奖励、能耗和耗时。

## 语义输入和对照

`drone_rl/semantics.py` 中的 `MOCKS` 是 12 条固定的内存样例。每局将其中 10 条随机分配给地图上的目标。无需图片、数据集、模型权重、网络连接或 VLM 推理。

字段依次为 `category`、`visibility`、`vegetation`、`wrap_sign`、`exposed_edge`、`near_structure`，按各自词表独热编码成 22 维。每条样例的成功率和缠绕率只供仿真器判定结果，其余概率对应抓取失败。所有概率均为演示假设，不能用于估计真实无人机的作业表现。

以下对照将 22 维输入清零并重新训练。两种模式使用相同种子时，地图、目标属性、每个目标的潜在抓取结果都相同，访问顺序不会改变抽样。

```bash
python -m drone_rl.train --no-semantics
python -m drone_rl.evaluate runs/crowdnav-geometry/best.pt --episodes 100
```

评估只检验新布局和随机结果，仍然使用同一组 mock 样例。

## CrowdNav 集成

`crowd_sim/` 保留 [CrowdNav 的 CrowdSim](https://github.com/vita-epfl/CrowdNav/tree/20d678085c06831e658a65b9e20c8bb6f6ecdc10/crowd_sim) 静态场景代码和 MIT 许可。沿用其 Robot、ActionXY、连续线段碰撞检测、危险距离惩罚和目标到达判定。原库的 `humans` 列表在这里仅承载速度为零的固定圆盘。RVO2 中恰好只有一个可移动智能体。未加载 SARL，训练策略仍为天授 PPO。

`drone_rl/navigation.py` 用带净空的 A* 找到可通行走廊，再用 RVO2 可见性查询去掉多余转折。ORCA 根据固定多边形边界计算速度，CrowdSim 每 0.25 秒推进一次位置。物理半径 0.48 m，进入障碍边缘 0.35 m 内会产生额外距离惩罚，碰撞扣 10 分并终止。回放按仿真时间插值，不会重新抽取抓取结果。

## 环境接口

导入 `drone_rl` 后可用 `gymnasium.make("DroneCleanup-v0")`。地图为 25 × 25 格，每格 2 m。一次水平飞行执行一整段航线，速度上限 5 m/s，巡航高度 8 m，作业高度 0.5 m。三个圆形障碍全高度禁飞。每局最多 300 秒，电量 100，空载每秒消耗 0.33，载物时每秒消耗 0.40。

| 观测 | 形状 | 内容 |
| --- | --- | --- |
| drone | 8 | 水平位置、高度、剩余电量和时间、是否载物、是否在回收点、可选目标比例 |
| targets | 10 × 26 | 相对坐标、直线距离、可选标记和六字段编码 |
| mask | 16 | 合法动作，Actor 在 softmax 前屏蔽无效动作 |

动作 0–9 飞到对应目标上方，10 下降，11 上升，12 抓取，13 返航，14 投放，15 跳过。每个目标只尝试一次，最多携带一件。高层策略主要学习目标顺序、是否下降和何时空载返航。抓取后必须上升，载物时必须返航投放。空载返航结束本局。

原任务模式下，成功抓取 +1，回收点投放 +10，失败 −1，缠绕 −3，跳过 −0.1，电量耗尽或超时 −4。每步另扣本步能耗的 0.04 倍。回收数只统计已投放的物品。

本版假设目标位置已知。水草与附近结构通过目标属性描述，地图障碍独立于 mock 属性。抓取和缠绕用离散事件表示，尚未模拟旋翼动力学、抓具接触或水流。

## MuJoCo 三维飞行回放

在仓库根目录运行，默认使用 `runs/crowdnav/best.pt` 和种子 20000。首次使用时先按上文安装训练依赖并准备好 PPO 权重。当前 Mac 的 `rl` 环境已安装 MuJoCo。其他环境可用 `python -m pip install -r requirements-mujoco.txt` 安装可选依赖。

```bash
conda activate rl
mjpython -m drone_rl.mujoco_demo
```

macOS 打开原生窗口用 `mjpython`，Linux 和 Windows 用 `python`。默认以 MuJoCo 蓝色棋盘、原生侧栏和三维斜俯视角展示当前航段。用 `--scene river` 切回河面场景。选择 `--camera follow` 可近距离跟拍并在投放时自动拉远。用鼠标旋转、缩放，空格暂停或继续，左右键跳转 5 秒，V 切换跟拍、全局俯视与当前航段。关窗退出。可传入其他权重、种子、起始时间和倍速。

```bash
mjpython -m drone_rl.mujoco_demo runs/crowdnav/best.pt --seed 20000 --at 12 --speed 1.5
python -m drone_rl.mujoco_demo --check
python -m drone_rl.mujoco_demo --camera follow --at 15.1 --snapshot runs/mujoco/lab-pickup.png
python -m drone_rl.mujoco_demo --scene river --camera follow --duration 28 --speed 1.5 --video runs/mujoco/flight.mp4
```

`--check` 只做物理仿真，不需要图形界面。截图和视频需要可用的渲染环境，视频导出另需带 libx264 的 FFmpeg。加 `--camera overview` 可从上方查看整个场景。`--at` 和 `--duration` 的单位都是仿真秒，控制播放或导出区间。终端统计始终覆盖整局。

1. 天授 PPO 读取原有六字段 mock，沿用任务环境和 CrowdNav 的航线、耗时、抓取及投放结果。
2. 将航线和高度变化平滑为三维轨迹。位置和姿态控制器每 0.01 秒给 [Skydio X2](drone_rl/assets/skydio_x2/SOURCE.md) 的四个电机分配推力。MuJoCo 先完成整局动力学仿真，再由原生查看器回放，快进和回退都复用同一批状态。
3. `mock_delivered` 来自原任务环境。`contact_steps` 统计 MuJoCo 飞行中产生接触的步数。`tracking_rmse_m` 与 `peak_error_m` 分别表示机体相对平滑参考轨迹的位置均方根误差和最大误差，单位为米。

此入口保留原训练流程。吊线、垃圾跟随及落到回收点是事件驱动的演示，抓具接触、负载质量和水动力尚未建模。MuJoCo 的飞行状态与接触信息仅用于检查，不参与 PPO 奖励计算。

### 展示路径规划

在 MuJoCo 原生窗口按 V 循环切换跟拍、全局俯视和当前航段，L 可在全局俯视和当前航段视角中隐藏或显示航线。全局俯视保持地图朝向不变。棋盘场景在当前航段视角中从右往左展示飞行过程，右侧是起点，左侧是目标。每次切换航段时会重新取景，悬停期间保留刚飞完的航线。

棋盘场景用 2 m 方格作为水面位置的参照。在当前航段远景中，为了看清姿态，X2 的显示模型放大至 7.5 倍，仍使用仿真的位置与姿态。放大模型没有质量且不参与碰撞。跟拍模式使用原尺寸模型。

```bash
mjpython -m drone_rl.mujoco_demo --camera route --seed 20002 --at 28
python -m drone_rl.mujoco_demo --seed 20002 --at 28 --explain --snapshot runs/mujoco/lab-plan.png
python -m drone_rl.mujoco_demo --camera route --seed 20002 --at 33.6 --snapshot runs/mujoco/lab.png
python -m drone_rl.mujoco_demo --seed 20002 --at 28 --explain --video runs/mujoco/lab-route.mp4
```

红色短虚线表示直飞时无人机会和障碍物相交，叉号标出与该障碍中心最近的直线位置。白色折线表示所选算法的原始网格路径，默认为四邻域 A*。青色长虚线表示交给无人机的航线，默认先做可见性简化，各算法均采用 ORCA 调速。黄色实线随 MuJoCo 中无人机的位置延伸。线条按水平坐标绘制。棋盘场景在巡航高度附近分层显示，各颜色之间的高度差只用于区分线条。快退会按回放时刻重新绘制。

`--explain` 按 `--at` 选取整段航线。截图对比原始网格路径与规划航线，视频先分步展示直飞受阻（如有）、网格搜索结果和航线简化，再播放该段飞行。介绍画面每步停留两秒，这段时间与算法运行耗时无关。飞行时青色虚线只显示尚未飞完的部分，图例中的“规划全长”始终是整段规划长度。“仿真已飞”累计本航段内机体每 0.01 秒的水平位移，轨迹平滑及起止时间会影响这个数值。

使用当前权重和种子 20002 时，28.00 至 38.75 秒为回收点飞往泡沫块的航段。直线距离为 46.65 m，路径穿过桥墩。A* 网格路径长 64.00 m，最终规划长度为 51.53 m，比原始网格路径短 19.5%。这是该航段的路径简化结果，PPO 负责选择目标。

`--camera route` 和 `--explain` 导出 1920 × 1080 画面。默认棋盘航段图不带文字，可直接插入演示文稿。加 `--explain` 导出带中文图例的比较图或视频。带字幕的导出需要中文字体（macOS 黑体、Windows 微软雅黑或 Linux 的 fonts-noto-cjk）。原生窗口和全局俯视图不加字幕。

## 传统路径规划与 PPO 对照

同一地图上分两步比较。先固定回收点和目标，只切换绕障算法。再固定绕障算法，让不同策略决定访问顺序、是否下降和何时返航。PPO 沿用原有权重，默认训练与回放仍用 `shortcut`。

| 参数 `--planner` | 航点生成方法 |
| --- | --- |
| `astar4` | 四邻域 A*，只走水平或竖直网格边 |
| `astar8` | 八邻域 A*，用八方向距离作启发函数 |
| `dijkstra8` | 同一八邻域图上的 Dijkstra，启发值为零 |
| `shortcut` | 原有四邻域 A*，每次连接视线可达的最远后续航点 |

前 3 种只合并共线且同向的路段。八邻域的斜向代价为直行的 √2 倍，禁止从被阻挡的角点穿过。四种算法共用同一套障碍膨胀、ORCA 调速、碰撞检测和电量预算。四旋翼控制器在连续急转导致电机饱和时优先保持升力、横滚和俯仰，限制偏航力矩。

`--policy nearest` 按直线距离选最近目标并尝试抓取。`--policy rule` 优先选择未见明显缠绕的最近目标，只读取观测中的 `wrap_sign` 和几何信息。只剩明显缠绕目标时，能空载返航便返航，否则按动作掩码前往目标并跳过。`--policy ppo` 读取已有权重，选择概率最大的合法动作。三者都看不到预先抽取的抓取结果。

### 批量实验

```bash
conda activate rl
python -m drone_rl.compare --seed 20000 --episodes 100 --physics 6
```

默认输出到 `runs/compare/`，可用 `--out` 更改。每张地图对每个规划器独立测试 10 个从回收点出发的航段，再分别跑三种策略的完整任务。100 张地图产生 4,000 条航段记录和 1,200 局任务记录。相同种子复用布局、目标六字段和各目标的潜在抓取结果。省略 `--physics` 时无需安装 MuJoCo。`--physics 6` 额外对前 6 张地图的全部 12 种组合做 X2 动力学回放。

- `report.md` 和 `summary.json` 汇总各组合的均值。逐航段和逐局记录分别在 `legs.csv` 和 `missions.csv` 中。`visits` 按选择顺序记录目标编号，从 0 开始。
- `guide_m` 为航点折线长度，`flown_m` 为 CrowdSim 每步累计的水平航程，`seconds` 为仿真耗时。`clearance_m` 取航段内机体边缘到障碍边缘的最小距离。
- `physics.csv` 单独记录 MuJoCo 接触步数及相对平滑指令的最大位置误差。打捞仍使用已有 mock 事件。

### 查看路线

```bash
mjpython -m drone_rl.mujoco_demo --seed 20002 --target 6 --planner dijkstra8
mjpython -m drone_rl.mujoco_demo --seed 20002 --policy nearest --planner astar8
python -m drone_rl.mj_compare --seed 20002 --target 6 --video --policies
```

`--target 6` 只飞回收点到编号 6 的航段，跳过选点与抓取。单航段和规则策略都不需要 PPO 权重。用 `--check` 可检查单条路线而无需打开窗口。

`mj_compare` 使用统一机位和仿真时钟，输出 1920 × 1080 的 `routes.png`，加 `--video` 导出 `routes.mp4`。每格是一架独立仿真的无人机，黄色实线表示 MuJoCo 已飞轨迹，青色虚线表示剩余规划航线。下方数值表示本段 CrowdSim 总航程和总用时，右上角表示当前时刻。

加 `--policies` 会读取 `--checkpoint` 指定的权重，默认使用 `runs/crowdnav/best.pt`，额外导出 `policies.png`。左右均使用 `shortcut`，对照最近优先和 PPO 的整局水平轨迹。H 表示回收点，数字是到访次序，空圈表示未访问，黄色实线为去程，青色虚线为返航。两条路线重合时虚线叠在实线上。
