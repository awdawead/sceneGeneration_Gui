# 场景2第一阶段 · 可行网格边界搜索

从 RL_Boundary 根目录运行，使用原 boundary_rl_gui 环境。所有新文件均位于 scenario_02。没有 GUI 接入，也没有注册到公共场景表。

## 快速运行

每次使用新的输出文件或目录。以下命令适用于 PowerShell。

```powershell
python -m unittest scenario_02.test_scenario_02 -v
python -m scenario_02.runner --out scenario_02/reports/run01.json
python -m scenario_02.runner --boundary scenario_02/reports/run01.json --target 1 --out scenario_02/reports/run01_one.json
python -m scenario_02.seed_filling.benchmark --out scenario_02/reports/compare02.json
```

第二条搜索默认目标 0，第三条读取第二条的边界，直接复验 1 侧并填充。复用结果时，累计指标仍包含产生这条边界的 RL 调用，新增的实际开销见 filling.actual_queries。未找到边界时只返回失败记录，不伪造种子。只复用可信的、同一标准 CSV 的 runner 输出。

## 文件索引

| 相对路径 | 用途 |
|---|---|
| __init__.py、runner.py | 独立包、两阶段入口、指标与结果 |
| data/raw/trap_center_sweep.csv | 桌面 scene3 原文件的副本 |
| conversion/convert_dataset.py | 原始布尔字段映射、转换、回读校验 |
| data/processed/decision_space.csv | 完整矩形网格，含不可行点 |
| data/processed/decision_space_config.json | 轴值、维度、单位与计数 |
| data/processed/conversion_report.json | 来源与验收 |
| domain.py | 标准输入检查、索引、可行集合、连通分量、路径与缓存 |
| assets/configs/search_config.json | 数据、模型、种子和搜索预算 |
| assets/configs/seed_filling_config.json | 填充参数与目标侧 |
| rl_boundary/environment.py | 观测、动作屏蔽和图上细化 |
| rl_boundary/search_boundary.py | 网络、权重加载、推理与边界验证 |
| rl_boundary/train_dqn.py、evaluate_dqn.py | 训练、续训、独立评估 |
| assets/models/transfer/scene02_transfer_best.pt | 迁移候选 |
| assets/models/scratch/scene02_scratch_best.pt | 从头训练候选 |
| 两个候选目录各自的 training.json、resume.pt、evaluation.json | 验证历史、训练结束检查点、逐轮评估 |
| assets/baseline_proxy/dqn_best.pt | 选定的 scratch 副本 |
| seed_filling/search.py、benchmark.py | 目标扩展、参数对比 |
| reports/filling.json | 12 组参数各 10 次对比 |
| reports/target_0.json、target_1.json | 同一边界的两组完整结果，含逐次查询与目标坐标 |
| test_scenario_02.py | 临时网格、非法输入、断连和真实代理回归 |

## 数据契约

原始 x_m、y_m 映射为 x、y，feasible 控制 success 是否有效。原始不可行行的 False 占位清空。标准字段为 scenario_id,x,y,feasible,binary_result。不可行行必须空标签或 None。拒绝无穷、NaN、重复、缺点、不等距或单值轴。坐标按可解析的十进制规则轴提供，建议先在上游统一精度，避免浮点累积尾差。仅凭 CSV 无法辨认整行或整列都缺失且剩余轴仍等距的情况，现场应对照预期轴值核验 JSON。原始字段变化时只需适配转换器。

当前 x、y 均为 −270 到 270 m，间隔 5 m。109 × 109 = 11881，8935 可行，2946 不可行。0 类 809，1 类 8126。重复、缺点和非法行均为 0。可行图 1 个连通分量，0 类 98 个四邻域分量，1 类 72 个。

## 搜索与训练

状态为 10 个位置和查询统计、6 个压缩轴描述、6 个保留边界特征、最近 8 次实际调用各 4 项及 9 个动作掩码。规则网格索引除以轴长度减一，等价于物理坐标归一化。边界细化在动作内部完成，策略无需在细化中决策，保留位为零。

动作 0–3 为正交单步，4–7 为约轴跨度 10% 的索引步，8 为全域随机未查可行点。长步检查中途所有节点。仅全局动作可跨可行分量。每个分量各自记录已发现标签，在同一分量首次找到异标签后，沿 BFS 可行路径二分，已知中点复用缓存。只有相邻且 0/1 两侧都实际查到才成功。决策步上限和实际调用预算各自独立，默认各 200。图遍历不读取评价标签。

场景1使用 SB3 掩码 DQN，场景2独立实现 PyTorch 63→64→64→9、ReLU、掩码贪心和掩码目标值。迁移严格加载场景1 ZIP 中在线及目标网络各三层权重和偏置，重新建立优化器与经验池。CPU、训练种子 42、Adam 0.0001、折扣 0.99、批量 32、预热 1000 步、目标网络每 1000 步同步、奖励为成功 1 减去动作新增调用数 × 0.01。两组各至少 6000 个决策步，完成最后一局再保存。验证种子 71、73 各 25 局，先比较成功率，再比较平均与最大调用次数。初始权重也参与验证。resume.pt 用于从已保存的结束状态追加训练，包含优化器、经验池及随机状态。续训会按追加后的总步数更新探索调度，不保证与一次性长训练完全相同。

复现实验请用新目录：

```powershell
python -m scenario_02.rl_boundary.train_dqn --pretrained data/test_case_2/models/final_model.zip --out scenario_02/assets/models/transfer02 --name scene02_transfer_best.pt
python -m scenario_02.rl_boundary.train_dqn --out scenario_02/assets/models/scratch02 --name scene02_scratch_best.pt
python -m scenario_02.rl_boundary.evaluate_dqn --model scenario_02/assets/models/scratch02/scene02_scratch_best.pt --seeds 101 202 303 404 505 --episodes 100 --out scenario_02/reports/scratch02.json
```

## 代理评估与选择

每个种子 100 局，交替使用全域随机可行起点和紧邻不可行点的起点，各 250 局。两组逐局起点相同。所有成功局均强制验证 0/1 四邻域，非法调用直接抛错。以下统计含起点和细化调用。

| 模型 | 训练步 / 局 | 成功 | 平均 | 中位 | 最大 | 近障碍成功 | 非法 / 不可行 |
|---|---:|---:|---:|---:|---:|---:|---:|
| transfer | 6011 / 529 | 500/500 | 11.962 | 10 | 63 | 250/250 | 0 / 0 |
| scratch | 6005 / 611 | 500/500 | 11.850 | 11 | 40 | 250/250 | 0 / 0 |

按上述种子顺序，迁移平均调用 12.54、12.45、10.85、11.91、12.06，从头训练 11.74、12.55、11.28、11.94、11.74。两组成功率相同，scratch 平均略低，最大更低，选其作为首版代理基准。迁移中位数较好。本次是同一地图的不同起点测试，训练仅用一个种子，不能推断现场泛化或统计显著性。基准 SHA-256 为 383113D47B3B37D0984492774C11DC19C6E0A260E862EC172661E3D73CF61E81。

## 填充和指标

首轮复验选定侧的单个种子。后续从已发现目标点的四邻域队列取未查点，另用打乱的可行点列表无放回全域采样。局部不足时仍继续全局探索。局部与全局共用填充缓存，独立于 RL，跨阶段再次评价计次。每阶段边界由实际预算或终止条件确定。目标集合 filling.targets 仅包含填充命中的点，metrics.discovered 是两阶段目标坐标并集。

以可行总数 N 为分母，实际调用 Q 为两阶段之和。效率 (N−Q)/N。真值 T/N、已发现比例 F/N、相对误差 |T−F|/T、覆盖率 F/T。T 为真值目标数，F 为两阶段去重目标数。T 为零时误差和覆盖率为空。JSON 比例为 0–1 的小数，效率在重复评价很多时可为负。已发现比例是已知下限，不是无偏抽样估计。

默认局部 3、全局 4、连续无新增 50、轮数 1000、额外预算 null、种子 42。代理 0 类 10 次平均覆盖 90.72%，平均两阶段 3514.4 次。优先覆盖可尝试全局 6、连续无新增 100，平均覆盖 98.52%，调用 7105.9 次。完整参数组合见 reports/filling.json。默认示例 RL 14 次，0 侧 (−250,120)，1 侧 (−245,120)。0 类发现 755/809，累计 4636 次。1 类发现 6474/8126，累计 7008 次。目标切换示例未重跑 RL。

## 仿真电脑迁移

复制整个 scenario_02 到已有项目根目录。保留现有环境。配置内相对路径以 scenario_02 为基准，命令行路径以当前工作目录为基准。标准 CSV 和 JSON 必须配套。

```powershell
python -m scenario_02.conversion.convert_dataset incoming.csv --out scenario_02/data/site01
python -m scenario_02.rl_boundary.evaluate_dqn --data scenario_02/data/site01/decision_space.csv --model scenario_02/assets/baseline_proxy/dqn_best.pt --out scenario_02/reports/site01_baseline.json
python -m scenario_02.rl_boundary.train_dqn --data scenario_02/data/site01/decision_space.csv --pretrained scenario_02/assets/baseline_proxy/dqn_best.pt --out scenario_02/assets/models/site01_fine --name dqn_finetuned.pt
python -m scenario_02.rl_boundary.train_dqn --data scenario_02/data/site01/decision_space.csv --out scenario_02/assets/models/site01_scratch
python -m scenario_02.rl_boundary.train_dqn --data scenario_02/data/site01/decision_space.csv --resume scenario_02/assets/models/site01_scratch/resume.pt --steps 6000 --out scenario_02/assets/models/site01_continue
python -m scenario_02.rl_boundary.evaluate_dqn --data scenario_02/data/site01/decision_space.csv --model scenario_02/assets/models/site01_fine/dqn_finetuned.pt --out scenario_02/reports/site01_fine.json
python -m scenario_02.rl_boundary.evaluate_dqn --data scenario_02/data/site01/decision_space.csv --model scenario_02/assets/models/site01_scratch/dqn_retrained.pt --out scenario_02/reports/site01_scratch.json
```

评估后人工复制 search_config.json 为现场配置，设置 decision_space_path、decision_space_config_path 指向 data/site01 下的文件，再手动设置 model_path。若直接使用基准则维持原模型路径。通过 runner --config 指定现场配置。训练不会自动切换。现场分布、耗时与效果仍待验证。
