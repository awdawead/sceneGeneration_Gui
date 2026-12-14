# 场景4后端

场景4来源于 `Interference_Boundary_Deployment`。代码、数据和模型已复制到本项目内，运行时不依赖原桌面文件夹。没有重新训练模型。现在已接入方案C桌面页面，场景1继续使用原有二维页面和算法。

## 桌面使用

启动 `main.py` 后点击左侧“场景4”。左侧修改五维取值域和运行参数，右侧展示阶段状态、已确认初值、填充统计及至少10行评价记录。初值、全部评价、填充标签1结果和日志分别展示。

修改最小值、最大值或间隔后，点击“应用取值域”。所有选定点必须存在于原数据；不插值、不改写测试数据。普通固定间隔要求范围差值可以整除。间隔为0时显示“原始节点”，保留范围内的全部原始离散取值；航路点经度包含一个非等间距末端，默认使用此模式以保留全部12个值。

取值域限制通过保留原索引、限制动作到所选节点实现，输入归一化仍使用原模型网格；较大间隔时相邻动作连接所选轴上的相邻节点。修改取值域会改变策略可用动作，因此效果仍需结合实际数据验证。应用不同网格会清空当前初值和记录，历史导出保留。

点击“初值生成”后可单独执行“种子填充优化”，或直接“运行完整试验”。两个阶段在后台线程执行，支持暂停、继续、停止；运行时禁止修改参数和切换场景。停止填充会保存已完成的评价结果。关闭运行中的窗口时先停止线程再退出。运行结果自动保存，也可另选目录导出。

强化学习决策移动次数、标签读取记录（含缓存命中）、填充评价次数分别统计。界面不会把路径步数当成实际试验次数。场景4的标签1沿用数据中成功标记的含义。

## 文件职责

| 路径 | 作用 |
|---|---|
| `app/integrations/scenario_four/paths.py` | 根据当前项目位置解析资源和输出路径，支持整体迁移项目。 |
| `runner.py` | 提供 `ScenarioFourRunner.describe()` 和 `run()` 后端接口；连接初值生成、填充和结果导出。 |
| `domain.py` | 校验可编辑取值域，筛选原始索引，限制合法动作和邻居，保留原模型归一化。 |
| `app/ui/scenario_four_page.py` | 场景4方案C页面、五维表格模型、后台工作线程、分批进度信号及暂停/停止。 |
| `app/ui/main_window.py` | 在场景4入口切换到独立页面，协调全局场景切换、侧栏导航和关闭窗口；不把五维任务交给场景1工作线程。 |
| `__main__.py` | 场景4独立命令行入口，不启动 Qt。 |
| `rl_boundary/environment.py` | 五维离散网格、可行性检查、动作掩码、数据评价和边界判断。 |
| `rl_boundary/dqn_agent.py` | PyTorch DQN 网络、动作选择、经验回放和更新逻辑。 |
| `rl_boundary/search_boundary.py` | 加载已训练模型生成边界初值；`find_boundary()` 返回内存结果，不写文件。 |
| `rl_boundary/train_dqn.py` | 显式运行时才进行训练；支持预训练和断点续训。不会在界面启动或普通推理时调用。 |
| `rl_boundary/evaluate_dqn.py` | 批量评估模型并与随机策略比较。 |
| `rl_boundary/random_boundary_search.py` | 随机策略评估基线。 |
| `seed_filling/search.py` | 原新版多维填充算法，保留候选顺序、随机策略、停止条件和缓存优化。 |
| `seed_filling/inputs.py` | 校验强化学习输出与数据网格，提取目标侧初值。 |
| `seed_filling/run_seed_filling.py` | 单独填充入口及多维 CSV/JSON 导出。 |
| `preprocessing/` | 原始扫参数据转换、决策空间配置生成、数据及边界验证；不在普通运行中自动重建数据。 |
| `data/scenario_four/configs/` | 决策变量、训练、推理和填充配置。 |
| `data/scenario_four/models/` | 已训练最佳模型、最新模型及续训检查点。 |
| `data/scenario_four/baseline_v1/` | 冻结模型及训练配置、日志、评估报告，用于版本和哈希识别。普通推理默认加载这里的 `dqn_best.pt`。 |
| `data/scenario_four/data/raw/` | 原始 `sweep_results.csv`。 |
| `data/scenario_four/data/processed/` | 30,240个五维网格点及离线验证边界表；推理不读取验证边界表。 |
| `data/scenario_four/outputs/dqn_training_log.csv` | 随检查点带入的训练日志，供显式续训使用。 |
| `data/scenario_four/import_manifest.json` | 原始代码哈希和导入资产哈希，便于核对来源。 |
| `outputs/scenario_four/` | 当前项目的场景4运行结果，每次完整服务调用创建独立目录。 |

## 运行

在项目根目录使用已经安装依赖的解释器：

```powershell
# 完整流程，默认使用已训练模型；不训练
D:\python311\python.exe -m app.integrations.scenario_four

# 仅生成初值
D:\python311\python.exe -m app.integrations.scenario_four --mode seed

# 设置搜索和填充上限
D:\python311\python.exe -m app.integrations.scenario_four --max-steps 100 --max-iterations 1000 --max-no-improvement 20 --max-queries 4000

# 对某次导出的强化学习初值单独填充
D:\python311\python.exe -m app.integrations.scenario_four --mode fill --seed-file "outputs\scenario_four\run_实际目录\boundary_seed.json"
```

服务返回独立的五维结果字典，不把五维参数压缩成场景1的 a、b。完整运行输出 `boundary_seed.json`、`run_metadata.json` 以及 `filling/` 下的查询轨迹、关键场景表和统计结果。CSV动态包含全部五维索引和物理变量。

```python
from app.integrations.scenario_four.runner import ScenarioFourRunner

backend = ScenarioFourRunner()
description = backend.describe()
result = backend.run(export=False)  # 内存运行，不导出文件
```

原模块也可通过 `python -m app.integrations.scenario_four.rl_boundary.train_dqn` 显式训练。训练会更新场景4 `models/` 与训练日志，普通推理使用的 `baseline_v1/` 保持独立；新训练模型需通过推理配置显式选用。不要直接运行包内 `.py` 文件。

## 本轮保留的算法边界

- 附带模型为五维、10动作；变量顺序为声源级、声源速度、声源经度、声源纬度、航路点经度。模型不能用于场景1。
- 初值只使用强化学习找到的目标侧点。未找到边界时，保留新版的跳过填充行为，不自动加入随机初值。
- 填充只支持目标标签1。数据的1源于 `success=True`，是否作为业务上的关键场景还需确认；当前导出保留原算法命名。
- 强化学习的步数是策略移动次数，不是数字试验次数。边界判断会额外读取邻居结果，路径与评价记录应分别展示。
- 原样本 `scenario_id` 是记录编号；所属业务场景4记录在运行元数据，不改写原样本编号。
- 场景4使用独立 Qt 工作线程、控制按钮和记录表；场景1工作线程不负责五维任务。场景4当前不提供二维网格或空间轨迹回放。
- 新后端推理使用当前已有的 NumPy、PyTorch，无需新增界面依赖。本次未验证其他电脑上的离线安装包。
