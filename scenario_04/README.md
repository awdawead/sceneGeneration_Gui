# 场景4（scenario_04）

场景4来源于 `Interference_Boundary_Deployment`。代码、数据和已训练模型随本目录提供，桌面页面沿用项目深蓝主题。

## 移植到其他项目

1. 将整个 `scenario_04/` 放到目标项目根目录，保留该目录内的层级。后端依赖 NumPy 和 PyTorch，嵌入桌面页面另需 PyQt6。
2. 要独立跑算法，在目标项目根目录执行 `python -m scenario_04`。默认读取本目录内的模型和评价数据。原有仿真样本目录在新电脑上变更时，再修改转换配置的 `input_dir`。
3. 要嵌入 PyQt6 主窗口，在场景4入口导入 `from scenario_04.ui.scenario_04_page import ScenarioFourPage`，创建页面并加入目标窗口的内容区。页面负责后台任务和结果展示。宿主可监听 `busy_changed` 和 `status_changed`，据此管理场景切换、状态栏和关闭窗口，关闭时可调用 `stop()`。本项目接法见 [main_window.py](../app/ui/main_window.py)。页面可沿用目标窗口的 Qt 主题。

`paths.json` 统一设置本场景的路径。默认相对路径随目录一起迁移。若使用外部模型、数据或输出目录，修改对应的路径项即可。此前产生的历史输出元数据保留了运行当时的文件位置。

## 桌面使用

启动 `main.py` 后点击左侧“场景4”。上方从左至右是参数配置、运行控制和运行状态。五维取值域与算法参数在参数配置中，初值生成、填充、暂停和导出等按钮在运行控制中，查询统计和填充进度在运行状态中。下方直接展示已确认种子、优化过程数据、标签1结果集合和运行日志，默认打开优化过程数据。

修改最小值、最大值或间隔后，点击“应用取值域”。所有选定点必须存在于原数据；不插值、不改写测试数据。普通固定间隔要求范围差值可以整除。间隔为0时显示“原始节点”，保留范围内的全部原始离散取值；航路点经度包含一个非等间距末端，默认使用此模式以保留全部12个值。

取值域限制通过保留原索引、限制动作到所选节点实现，输入归一化仍使用原模型网格；较大间隔时相邻动作连接所选轴上的相邻节点。修改取值域会改变策略可用动作，因此效果仍需结合实际数据验证。应用不同网格会清空当前初值和记录，历史导出保留。

点击“初值生成”后可单独执行“种子填充优化”，或直接“运行完整试验”。两个阶段在后台线程执行，支持暂停、继续、停止；运行时禁止修改参数和切换场景。停止填充会保存已完成的评价结果。关闭运行中的窗口时先停止线程再退出。运行结果自动保存，也可另选目录导出。

“运行单次试验”按当前已应用网格选择五个参数，查询该节点的 0/1 结果，并追加到优化过程数据。单次试验记录可随其他试验结果导出到 `single_trials.csv`。高级评价上限可在填充配置或命令行中设置。

运行状态分别显示强化学习决策步数、单次试验次数和填充评价次数。各阶段查到的标签1点按节点去重，汇入界面的标签1结果集合。尚未运行填充时，填充评价次数显示“未执行”。完整试验没找到边界初值时，从当前取值域随机选一个可行点继续填充。初值表和日志会标明随机来源。场景4的标签1沿用数据中成功标记的含义。

## 文件职责

| 路径 | 作用 |
|---|---|
| `paths.py` | 从项目路径配置选择场景4资源，并成对解析当前使用的数据表和网格配置。 |
| `runner.py` | 提供 `ScenarioFourRunner.describe()` 和 `run()` 后端接口；连接初值生成、填充和结果导出。 |
| `domain.py` | 校验可编辑取值域，筛选原始索引，限制合法动作和邻居，保留原模型归一化。 |
| `ui/scenario_04_page.py` | 场景4的三模块页面、五维表格模型、后台工作线程、分批进度信号及暂停/停止。 |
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
| `preprocessing/convert_simulation_data.py` | 将仿真事件 CSV 批量转换成场景4数据，输出参数与源文件映射、缺失组合及校验报告。 |
| `assets/configs/` | 决策变量、训练、推理和填充配置。 |
| `assets/models/` | 已训练最佳模型、最新模型及续训检查点。 |
| `assets/baseline_v1/` | 冻结模型及训练配置、日志、评估报告，用于版本和哈希识别。普通推理默认加载这里的 `dqn_best.pt`。 |
| `assets/data/raw/` | 原始 `sweep_results.csv`。 |
| `assets/data/processed/` | 30,240个五维网格点及离线验证边界表；推理不读取验证边界表。 |
| `assets/outputs/dqn_training_log.csv` | 随检查点带入的训练日志，供显式续训使用。 |
| `assets/import_manifest.json` | 原始代码哈希和导入资产哈希，便于核对来源。 |
| `outputs/` | 当前项目的场景4运行结果，每次完整服务调用创建独立目录。 |

## 运行

在项目根目录使用已经安装依赖的解释器：

```powershell
# 完整流程，默认使用已训练模型；不训练
D:\python311\python.exe -m scenario_04

# 仅生成初值
D:\python311\python.exe -m scenario_04 --mode seed

# 设置搜索和填充上限
D:\python311\python.exe -m scenario_04 --max-steps 100 --max-iterations 1000 --max-no-improvement 20 --max-queries 4000

# 对某次导出的强化学习初值单独填充
D:\python311\python.exe -m scenario_04 --mode fill --seed-file "scenario_04\outputs\run_实际目录\boundary_seed.json"
```

服务返回独立的五维结果字典，不把五维参数压缩成场景1的 a、b。完整运行输出 `boundary_seed.json`、`run_metadata.json` 以及 `filling/` 下的查询轨迹、关键场景表和统计结果。CSV动态包含全部五维索引和物理变量。

```python
from scenario_04.runner import ScenarioFourRunner

backend = ScenarioFourRunner()
description = backend.describe()
result = backend.run(export=False)  # 内存运行，不导出文件
```

原模块也可通过 `python -m scenario_04.rl_boundary.train_dqn` 显式训练。训练会更新场景4 `assets/models/` 与训练日志，普通推理使用的 `assets/baseline_v1/` 保持独立；新训练模型需通过推理配置显式选用。不要直接运行包内 `.py` 文件。

## 转换和启用仿真数据

1. 在 `assets/configs/simulation_conversion_config.json` 填写 `input_dir`，或运行时提供 `--input-dir`。文件名从右向左分隔出速度、航路点经度、声源经度、声源纬度和探测距离，距离转声源级的映射由配置定义。事件列含成功关键词且同一条事件没有排除短语时，记为标签1。根据实际仿真事件格式核对这两个配置项。
2. 在项目根目录运行以下命令。默认输出在 `scenario_04/outputs/simulation_data/run_...`，每次转换各有独立目录。成功批次包含 `decision_space.csv`、`decision_space_config.json`、`scenario_mapping.csv` 和边界参考表。检查 `conversion_report.json`、`conversion_errors.csv` 及 `missing_states.csv`。缺失清单使用物理参数列名。

   ```powershell
   python -m scenario_04.preprocessing.convert_simulation_data --input-dir "E:/仿真样本"
   ```

   也可以在 PyCharm 中直接运行 `convert_simulation_data.py`。请先在转换配置中填写 `input_dir`，或在运行配置的参数栏传入 `--input-dir "E:/仿真样本"`。

3. 在 `assets/configs/search_config.json` 中把 `simulation_run` 设为这次转换的目录，例如 `"outputs/simulation_data/run_实际批次"`。程序成对加载该批次的数据和配置，并检查转换报告。改回 `null` 可切回原数据。重启界面，重新生成强化学习初值，再执行填充。沿用已有模型时，应在新数据上评估找点效果。

`paths.json` 集中管理资源根目录、输出目录、算法配置和训练文件位置。相对的资源根目录和输出目录以 `scenario_04/` 为基准。场景4搜索、填充、训练与转换配置的位置及训练产物路径以 `asset_root` 为基准。搜索配置里的 `decision_space_path`、`decision_space_config_path`、`model_path` 也以 `asset_root` 为基准。`simulation_run` 与转换配置里的 `input_dir`、`output_dir` 若为配置中的相对路径，则以 `scenario_04/` 为基准。命令行显式传入的相对路径以当前工作目录为基准。配置使用绝对路径时支持 `E:/目录` 写法。复制仿真批次时，保留转换报告及配套的数据表和网格配置。

## 本轮保留的算法边界

- 附带模型为五维、10动作；变量顺序为声源级、声源速度、声源经度、声源纬度、航路点经度。模型不能用于场景1。
- 填充优先使用强化学习找到的目标侧点。正常结束但未找到边界时，按随机种子从当前可行节点等概率选一个，查询后开始填充。初值为0时先做全局探索，找到标签1后再从目标点扩展。主动停止或运行失败时不会自动回退。
- 填充只支持目标标签1。数据的1源于 `success=True`，是否作为业务上的关键场景还需确认；当前导出保留原算法命名。
- 强化学习的步数是策略移动次数，不是数字试验次数。边界判断会额外读取邻居结果，路径与评价记录应分别展示。
- 原样本 `scenario_id` 是记录编号；所属业务场景4记录在运行元数据，不改写原样本编号。
- 场景4使用独立 Qt 工作线程、控制按钮和记录表；场景1工作线程不负责五维任务。场景4当前不提供二维网格或空间轨迹回放。
- 新后端推理使用当前已有的 NumPy、PyTorch，无需新增界面依赖。本次未验证其他电脑上的离线安装包。
