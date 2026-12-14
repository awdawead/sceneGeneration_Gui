# 测试场景优化模块

本项目使用 Python 3.11 和 PyQt6 构建科研试验桌面界面。保留场景1～5的入口。场景1为二维网格试验，场景4已接入五维算法及独立的方案C桌面页面；场景2、3、5待配置。场景4不使用场景1的模型。

场景4的文件职责、使用方式、运行命令和当前限制见 [场景4说明](docs/scenario_four_backend.md)。点击左侧“场景4”即可打开五维试验页面；场景1的页面与算法保持独立。

当前场景1流程：

**设置二维决策网格 → 强化学习生成初值 → 优先使用该初值，未找到则从当前网格随机选一点 → 种子填充场景优化 → 查看与导出结果。**

决策网格、固定测试数据和已训练模型分别管理。应用不会改写测试数据，也不会重新训练模型。

## 1. 安装、启动与测试

在项目根目录执行。当前机器已安装依赖的解释器是 `D:\python311\python.exe`：

```powershell
D:\python311\python.exe main.py
D:\python311\python.exe -m pytest
```

新环境可按下面方式创建虚拟环境：

```powershell
D:\python311\python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m pytest
```

不要直接运行 `app/ui/main_window.py`。PyCharm 的启动脚本应为根目录的 `main.py`，工作目录为项目根目录，解释器使用已安装依赖的 Python 3.11 环境。

### 根目录文件

| 文件 | 在项目中的作用 |
|---|---|
| `main.py` | 唯一桌面程序启动入口；创建 QApplication、设置应用信息、读取主题样式、构建 MainWindow 并进入 Qt 事件循环。 |
| `requirements.txt` | 记录运行与测试依赖：PyQt6、Pillow、NumPy、pytest、Gymnasium、Stable-Baselines3、PyTorch、h5py。当前使用版本下限约束，并非精确锁定环境。 |
| `pyproject.toml` | 配置 setuptools 构建后端，以及 pytest 的项目根目录导入路径、测试目录和输出参数。 |
| `.gitignore` | 排除 Python 缓存、pytest 缓存、虚拟环境和生成的运行结果。 |
| `README.md` | 说明当前操作流程、代码职责、数据约定、参数和限制。 |

PyQt6负责界面与线程信号；Gymnasium、Stable-Baselines3和PyTorch用于已训练智能体；NumPy用于数组及随机候选；Pillow用于导出动画；pytest用于验证。h5py供保留的MAT读取功能使用，当前固定测试表推理路径不读取MAT文件。

## 2. 场景1怎么使用

1. 设置 a、b 的最小值、最大值、间隔。
2. 点击“应用”，生成二维决策节点并更新两张过程图的网格背景，保持当前数据页不变；独立的“决策变量网格”页已移除。
3. 选择最大化或最小化，配置初值生成查询预算和填充停止条件。
4. 点击“强化学习初值生成”，确认后再点击“种子填充场景优化”；也可点击“运行完整试验”连续执行两个阶段。
5. 查看两个过程图、评估结果表、初始种子表、关键场景集合和运行日志。
6. 自动保存结果，或使用“导出试验结果”另存。

“运行单次试验”通过控制器调用场景评价接口，结果数值使用只读框、结果说明使用可换行文字，并记入当前优化过程数据；不会启动两个算法阶段。当前仍使用固定测试数据，运行控制区不再显示平台连接提示。标签1表示关键场景、标签0表示非关键场景，成功/失败尚无业务映射。

“强化学习初值生成过程”按实际请求顺序连接查询点，用箭头表示方向、编号表示先后，并标出起点和当前末点。实线表示策略查询，橙色虚线表示全局跳转，紫色点线表示边界细化；连线不表示中间节点已被查询。重复访问同一点时保留各次编号，悬停可查看完整访问序号、查询类型及缓存命中。点较多时图上抽样显示编号，完整顺序保留在记录中。种子确认GIF和PNG同步显示查询路径。

运行期间禁用参数编辑、场景切换和重复启动。暂停、继续、停止通过线程事件协作完成。关闭正在运行的窗口时先请求停止，后台任务结束后再退出。

### 决策网格与固定测试数据

| 内容 | 当前规则 |
|---|---|
| 决策网格默认值 | a：0～2700、间隔20；b：2～5、间隔0.1；共136×31＝4216个可选节点。 |
| 可调整内容 | 两个变量的范围与间隔均可编辑，每个轴至少两个取值，最大值需落在网格上，节点总数上限100000。 |
| 应用参数 | 只生成内存中的决策网格和图上灰点，不修改固定测试文件、标签、连通区域或元数据。 |
| 未应用的编辑 | 点击运行或单次试验时会提示先应用参数，不会自动应用。 |
| 改变网格后的结果 | 清空当前旧种子与评估结果，历史导出目录保留。重复应用相同网格不会清空结果。 |
| 固定测试数据 | `data/scene_datasets/scenario_01.csv`，只通过(a,b)查找已有二值结果。 |
| 缺少对应结果 | 网格本身可以生成；算法启动前检查节点是否可评估，发现缺失即提示，不插值、不吸附、不补造标签。 |
| 重启程序 | 当前决策网格使用默认设置，固定测试数据保持原样。 |

例如把 a 设为0～2680、间隔40，算法只会选择0、40、80等坐标；查询时仍读取原固定测试数据中相应坐标的标签。若设为间隔10，产生原测试文件未包含的节点，则提示缺少对应试验结果。

固定测试文件包含4216行，字段为 `scenario_id,a,b,binary_result,grid_row,grid_col`。其中两个互不相连的四邻域连通区域标为1，其余为0。两区域分别421、422个节点，合计843个，占19.995256%，这是最接近总节点数20%的整数数量。改变决策网格不会重新划分这些区域。

## 3. 实际调用关系

```text
main.py
  → MainWindow                         界面、参数、图表、表格
  → ExperimentController              当前场景、状态、线程生命周期
  → QThread + ExperimentWorker         后台阶段调度
      → Case2AgentRunner               已训练模型确认0/1边界点对
      → SeedFillingRunner              使用其中一个端点进行填充

两个阶段共享：
  DecisionGrid                        当前允许选择的坐标和邻域
  load_truth() / CsvGridDataset.query  固定测试数据的按点评价接口

评估/阶段/完成信号
  → ExperimentController → MainWindow
  → export_service → animation_service
```

两阶段的行列索引都是**当前决策网格内的索引**。改变步长后，邻居关系由新网格决定；实际评价仍按物理坐标(a,b)查表，而不是按原CSV的行列直接取标签。

## 4. 应用源码逐文件说明

下表路径以项目根目录为基准。“主流程”表示启动界面或执行当前场景1时会调用；“离线工具/测试”表示不进入正常界面执行链路。

### 4.1 界面层：app/ui

| 文件 | 主要对象 | 作用与修改位置 |
|---|---|---|
| `app/ui/main_window.py` | `MainWindow` | 构建五个场景入口、待配置页面、参数配置、寻优目标、运行按钮、统计信息、图表、表格及日志；连接界面和控制器信号；负责网格参数应用、手动单点评估和导出目录选择。输入框的小数位由其中的 `setDecimals()` 设置，当前为2位；它同时限制可输入精度。三个参数子区复用当前配置，运行按钮集中放置，固定左侧导航与内容滚动区域分开。 |
| `app/ui/widgets/plot_canvas.py` | `PlotCanvas` | 用QPainter绘制决策节点、查询点、已确认种子及当前点；强化学习视图按请求顺序绘制路径、箭头、访问编号、起末点和分类型线段，支持悬停查看重复访问；填充和网格视图使用散点。灰色网格缓存为QPixmap；另保留得分曲线绘制能力。图例由外层ProcessView放在图下；轨迹仅保留白色末点菱形，填充仅显示单个粉色初值圈，不标出最后评估点白圈。 |
| `app/ui/widgets/process_view.py` | `ProcessView` | 两阶段共享的过程卡片：真实预算/轮数进度、图下图例、计时回放、暂停回放、滑块定位与显示全部；回放只改变可见切片，不改变业务快照。 |
| `app/ui/widgets/visuals.py` | `HeaderBanner`、`PanelGroup`、`StatusDecoration`、`tech_icon()` | 纯视觉组件：顶部渐变波纹、模块图标标题、静态立体方块及统一青色图标；不读取业务数据、不维护任务状态，也不产生动画定时任务。 |
| `app/ui/styles/arrow_up.svg`、`arrow_down.svg` | SVG图标 | 数值控件统一的上下箭头，避免主题导致原生箭头不可见。 |
| `app/ui/widgets/result_model.py` | `ResultTableModel` | QAbstractTableModel实现，供QTableView显示评估记录或种子端点；处理列名、数值格式、阶段、动作、缓存命中、关键场景及确认状态。完整过程保留原始字段，初值与关键场景使用各自精简列；发现轮次来自原始decision而非查询序号。 |
| `app/ui/styles/dark_theme.qss` | Qt样式表 | 保持原有深蓝主题，集中设置背景、字体、卡片、按钮、输入框、进度条、表格和标签页；新增控件沿用相同配色。main.py以绝对资源位置解析相对SVG图标。 |

输入控件精度和表格显示格式是两处设置：输入框看 `setDecimals()`，结果表数值格式看 `result_model.py` 中的格式化字符串。提高显示精度并不会增加固定测试文件中已有的坐标点。

### 4.2 流程控制与后台执行

| 文件 | 主要对象 | 作用 |
|---|---|---|
| `app/controllers/experiment_controller.py` | `ExperimentController` | 保存每个场景独立的配置和结果；应用决策网格、检查可评估范围、管理开始/暂停/继续/停止/重置；创建和回收QThread；接收评估及阶段信号、更新快照，完成后调用导出服务。 |
| `app/workers/experiment_worker.py` | `ExperimentWorker` | 在线程中按 `seed`、`fill`、`full` 模式调度算法；独立填充时使用已有种子，完整流程中先确认种子；填充前核对网格；通过Qt信号报告数据、阶段、完成或错误，不直接操作控件。 |

### 4.3 核心定义：app/core

| 文件 | 主要对象 | 作用 |
|---|---|---|
| `app/core/decision_grid.py` | `DecisionGrid`、`axis_values()`、`DEFAULT_GRID` | 定义独立于文件的二维决策网格；校验范围、步长、整除关系和节点上限；生成笛卡尔积坐标，提供坐标成员检查、网格参数和评价坐标覆盖检查。界面应用参数、强化学习和填充都使用它。 |
| `app/core/models.py` | dataclass数据模型 | 定义场景配置、试验配置、种子点、评估点和运行快照，统一各层传递的数据。还保留部分早期字段，是否生效见后面的参数说明。 |
| `app/core/enums.py` | `EvaluationMode`、`ObjectiveDirection`、`RunState` | 定义评价方式、最大化/最小化及空闲、种子确认、种子就绪、搜索、暂停、完成、停止、错误等状态。当前界面只运行二值评价。 |

`models.py`中的主要数据结构：

| 类型 | 当前含义 |
|---|---|
| `ScenarioConfig` | 场景编号、名称、范围、间隔和是否已实现。 |
| `ExperimentConfig` | 随机种子、寻优方向、种子确认预算、最大决策次数、填充迭代上限和连续无新增上限等参数。 |
| `SeedPoint` | 已确认端点的坐标、原始0/1标签、首次查询序号及当前网格索引。`score`在该类型中保存端点原标签。 |
| `SearchPoint` | 一次评估的坐标、原始值、方向归一化得分、网格索引、动作/轮次、来源、缓存标记、种子标记、关键场景标记和阶段。 |
| `ExperimentSnapshot` | 当前状态、进度、种子、两阶段记录及运行元数据，供界面统一刷新。 |
| `EvaluationResult` | 早期评价接口的保留结构，当前真实两阶段主流程不使用。 |

### 4.4 场景定义：app/scenarios

| 文件 | 主要对象 | 作用 |
|---|---|---|
| `app/scenarios/base.py` | `BaseScenario`、`grid_axis()` | 提供场景基础接口及基础坐标轴生成方法；子类实现目标评价。场景1的实际决策网格使用DecisionGrid。 |
| `app/scenarios/registry.py` | `build_registry()`、`PendingScenario` | 为二维控制器注册五个场景；只有场景1使用ScenarioOne。场景4由MainWindow分派到独立五维页面和后端，不进入二维控制器的算法流程；场景2、3、5待配置。 |
| `app/scenarios/scenario_one.py` | `ScenarioOne`、`load_truth()` | 绑定场景1固定测试表与独立决策网格；配置网格只更新内存对象与配置；校验可评估坐标；提供单点目标值查询及默认数据路径。 |

### 4.5 算法适配与填充

| 文件 | 主要对象 | 作用 |
|---|---|---|
| `app/integrations/case2_agent.py` | `Case2AgentRunner`、`AgentRunStopped` | 将原UUV模型和环境接到当前DecisionGrid；在CPU加载项目内冻结模型，将环境Oracle接到固定测试表；记录起点、策略查询、边界细化及缓存命中；核验实际查询过的相邻0/1点对；输出模型/数据摘要、网格与终止原因。 |
| `app/algorithms/seed_filling.py` | `SeedFillingRunner` | 当前实际运行的种子填充算法。使用一个已确认端点，每轮最多3个局部候选加1个随机未评估候选；提供暂停/继续/停止、停止条件、评价回调和统计元数据。最大化扩展1，最小化扩展0。 |

### 4.6 数据、结果与动画服务：app/services

| 文件 | 主要对象/函数 | 作用 |
|---|---|---|
| `app/services/csv_dataset.py` | `CsvGridDataset`、`load_csv_dataset()` | 只读加载测试表；检查字段、场景编号、二值标签、重复点、有限坐标及完整笛卡尔网格；按坐标精确查询标签，缺失时抛出异常。 |
| `app/services/export_service.py` | `make_run_dir()`、`export_csv()`、`export_results()` | 创建时间戳加UUID的独立运行目录；保存配置、元数据、种子、强化学习轨迹、填充结果及关键场景；按阶段调用动画服务。 |
| `app/services/animation_service.py` | `export_demo_animation()` | 名称沿用早期实现，当前实际用于两个真实算法阶段的记录回放导出；通过Pillow生成GIF与最终PNG；种子确认阶段按请求顺序画路径、方向和编号，区分跳转与细化；按点序或轮次抽样，最终帧包含全部已评估记录。 |
| `app/services/result_summary.py` | 统计与筛选规则 | 统一软件名称、演示来源、二值解释、非缓存试验计数、有效初值筛选、发现轮次与关键场景去重；供界面和导出复用。 |
| `app/services/truth_generation.py` | `generate_truth()`、`make_regions()` | 离线工具/测试使用。准备包含两个分离标签1区域的完整测试表、比例与摘要元数据；显式覆盖时备份旧文件。界面应用网格和正常算法运行均不调用它。文件中还保留独立的坐标轴生成工具。 |
| `tools/generate_csv_datasets.py` | 命令行 `generate()` | 离线数据准备入口，解析范围与间隔参数后调用truth_generation。只有明确要替换固定测试文件时才执行。 |

### 4.7 Python包初始化文件

下列文件目前只包含包说明，标识模块分组；不执行算法或训练，不应因为内容较少而当作业务代码删除。

| 文件 | 所属模块 |
|---|---|
| `app/__init__.py` | 应用总包。 |
| `app/algorithms/__init__.py` | 搜索算法模块。 |
| `app/controllers/__init__.py` | 流程控制模块。 |
| `app/core/__init__.py` | 核心数据与网格模块。 |
| `app/integrations/__init__.py` | 外部算法适配模块。 |
| `app/scenarios/__init__.py` | 场景模块。 |
| `app/services/__init__.py` | 数据与导出服务模块。 |
| `app/ui/__init__.py` | 界面模块。 |
| `app/ui/widgets/__init__.py` | 界面组件模块。 |
| `app/workers/__init__.py` | 后台任务模块。 |

## 5. 原强化学习代码、模型与实验代码

以下路径前缀为 `data/test_case_2/`。名称“Case 2”沿用原代码来源，在当前业务中只服务场景1。

| 相对该目录的文件 | 主要对象 | 当前作用 |
|---|---|---|
| `uuv_boundary_localization/agents/uuv_masked_dqn.py` | `UUVMaskedDQN`、`MaskedObservation` | 原智能体算法实现。基于Stable-Baselines3 DQN，对Q值施加合法动作Mask，并将原54维状态与9维Mask组合为63维观测；同时保留训练相关方法，当前应用只加载权重并调用predict。 |
| `uuv_boundary_localization/envs/uuv_rl_env.py` | `UUVRLEnv`、`UUVRLConfig` | 原Gymnasium环境：构造状态、9动作、动作Mask、历史、奖励、预算及终止原因；发现异标签后执行原有边界细化。细化属于种子确认阶段。 |
| `uuv_boundary_localization/envs/uuv_query_env.py` | `UUVQueryEnv` | 按网格索引查询，管理单次运行缓存、请求数与真实Oracle调用数，并确认四邻域0/1边界。应用适配器将其Oracle替换为固定测试表的坐标查询。 |
| `uuv_boundary_localization/envs/uuv_map_loader.py` | `UUVMap`、`load_uuv_map()` | UUVMap结构仍被当前环境使用；MATLAB v7.3读取、矩阵转置及覆盖校验功能保留，但当前主流程不调用MAT加载函数。 |
| `uuv_boundary_localization/experiments/non_rl_baselines/run_non_rl_baselines.py` | `midpoint()`及非强化学习基线 | 文件保留随机游走、全局随机加局部扩展、粗到细等独立基线试验。当前GUI不运行这些实验，但原RL环境直接引用其中midpoint进行边界细化，整份文件暂不能直接删除。 |
| `uuv_boundary_localization/experiments/stage2/evaluate_multiseed.py` | `SharedOracle`、`GlobalBudgetEnv`、`run_search()` | 原多起点/多种子搜索核心，支持跨轮共享Oracle预算和缓存。当前单种子GUI未接入，属于保留实验代码。 |
| `models/final_model.zip` | 已训练模型 | 当前使用的冻结智能体权重。正常试验不重新训练、不覆盖这个文件。 |
| `configs/config.json` | 原训练/环境配置 | 当前适配器读取environment，界面提供的查询预算和决策上限覆盖对应值；algorithm、训练步数、map_path、map_sha256、eval_start保留作来源记录，当前运行不依据它们定位测试表或重新训练。 |
| `data/batch_summary.mat` | 原始UUV数据 | 当前固定测试表主流程不读取，保留作训练来源追溯。 |

运行时，适配器将项目内 `data/test_case_2/` 加入Python模块搜索路径，再导入原包。PyCharm若提示该包未解析，可以将 `data/test_case_2/` 标记为Sources Root；不需要移动模型文件或修改为旧外部绝对路径。

### 种子填充参考原文件

| 文件 | 当前作用 |
|---|---|
| `data/seed_filling/reference/run_speed_release_seed_filling.py` | 用户提供脚本的参考副本，包含原填充策略、命令行入口及Matplotlib绘图。GUI运行应用适配器，不直接执行这份脚本。test_seed_filling.py替换外部加载器、关闭绘图后逐点对比算法结果。该副本依赖原csv_black_box等配套模块，项目未按独立命令行工具完整部署它，不能当作当前应用入口直接运行。 |

默认最大化分支保留原候选选择顺序；来源标记修正了原脚本在局部候选不足3个时可能把随机点标成局部点的问题。最小化是应用适配层扩展，使用0标签目标集合，不能把它说成原脚本已经实现的功能。

## 6. 参数、单种子和停止条件

以下为当前界面/控制器初始化时的默认值：

| 输入/设置 | 对应位置或字段 | 当前含义/默认值 |
|---|---|---|
| 决策变量范围与间隔 | `core/decision_grid.py:DEFAULT_GRID` | a为0～2700/20，b为2～5/0.1。界面应用后只改变当前决策网格。 |
| 寻优目标 | `ExperimentConfig.direction` | 最大化或最小化，默认最大化。 |
| 随机种子 | `ExperimentConfig.random_seed` | 默认42，用于起点及候选抽样，不改变固定测试标签。 |
| 确认预算 | `ExperimentConfig.max_evaluations` | 默认200，限制强化学习阶段的实际唯一Oracle查询数，含起点与细化查询。 |
| 内部决策上限 | `ExperimentConfig.search_iterations` | 保留原算法兼容参数，控制器默认200；界面不再提供输入项。本轮只删除输入控件，不改变算法原有停止逻辑。 |
| 填充迭代 | `ExperimentConfig.filling_max_iterations` | 默认1000；初始化评估计入一轮，后续每轮最多4个评估点。 |
| 无新增上限 | `ExperimentConfig.filling_max_no_improvement` | 默认20；连续相应轮数没有新增目标标签节点就停止。 |
| 局部/随机候选数 | `SeedFillingRunner.run()` | 当前固定为最多3个局部候选、最多1个随机未评估候选，尚未作为界面输入。 |

`ExperimentConfig`类中还保留 `threshold`、`threshold_direction`、`training_rounds`、`seed_count`等早期字段；它们不是当前界面可配置的算法停止条件。控制器中的 `seed_count=2`对应保留边界端点记录，不能据此推断当前支持两个或任意多个填充种子。

### 一个填充种子与两个边界端点

强化学习确认的是两个实际查询过的相邻端点：一个为0，一个为1。两点记录在种子表中，作为来源证明。填充算法只使用一个端点：

- 最大化：选标签1端点，扩展已发现的1标签目标。
- 最小化：选标签0端点，扩展已发现的0标签目标。

`SearchPoint.target_value`保存原始标签；`SearchPoint.score`最大化时为原标签，最小化时为1减原标签。`SeedPoint.score`保存端点原标签，供上述选择使用。

填充阶段与单次试验把实际评估结果为1的节点标为关键场景，与寻优方向分开；强化学习查询阶段保留原有is_critical标志。关键场景集合按坐标保留首次发现记录。数字试验执行比例为当前快照中非缓存评价调用次数除以当前有效决策网格节点数，跨阶段复验与重复单次试验分别计数，因此可能超过100%；无有效分母时显示--。该比例不代表已完成全区域识别。

### 两阶段分别停止

- 强化学习：找到边界、查询预算耗尽、决策上限、无合法动作或用户停止。
- 种子填充：达到迭代上限、连续无新增上限、当前决策网格全部评估或用户停止。
- 强化学习正常结束但未找到可用初值时，完整流程从当前决策网格等概率随机选一个点继续填充；只运行初值生成时不自动填充，结束后可点击“种子填充场景优化”触发同一回退逻辑。用户停止、模型报错、网格或数据校验失败不会触发自动回退。
- 连续无新增属于停止规则，不构成全局收敛或已找到全部区域的证明。

## 7. 固定数据与输出文件

| 路径 | 作用 |
|---|---|
| `data/scene_datasets/scenario_01.csv` | 当前固定测试文件，保存(a,b)到0/1的完整映射；正常运行只读。 |
| `data/scene_datasets/scenario_01.metadata.json` | 数据生成来源、网格形状、区域数、0/1数量、占比和文件摘要记录；不参与策略决策。 |
| `data/scene_datasets/backups/` | 显式离线替换测试数据时保留的旧版本，用于恢复或追溯。 |
| `outputs/scenario_01/run_时间_UUID/` | 每次运行的独立结果目录，避免覆盖历史试验。 |
| `outputs/scenario_03/`等旧目录 | 历史产物，不代表当前场景3已经接入算法。 |
| `outputs/ui_verification/` | 开发时离屏渲染的界面验证截图。 |

运行目录中的文件：

| 输出 | 内容 |
|---|---|
| `config.json` | 当前场景网格、随机种子、方向、确认预算、决策上限与填充限制。 |
| `run_metadata.json` | 模型/固定测试文件的路径与SHA256、决策网格、阶段终止原因及统计。 |
| `optimization_process.csv` | 完整过程记录，包含单次试验、强化学习和填充阶段；原始字段保留。 |
| `initial_values.csv` | 与初值集合相同的有效初值，包含原始发现轮次；seed_points.csv另保留两端点。 |
| `query_trajectory.csv` | 强化学习阶段完整请求记录，包含起点、策略查询、细化查询、动作、索引、标签与缓存命中。 |
| `seed_points.csv` | 强化学习确认的0/1端点，或填充回退时随机选择并实际评价过的初始点；source字段区分reinforcement_learning与random_grid。仅运行初值生成且未找到端点时保留表头。 |
| `seed_selection.gif`、`seed_selection.png` | 带方向箭头、查询序号、起末点及分类型连线的种子确认路径动画与最终帧，记录非空时生成。 |
| `search_results.csv` | 填充阶段完整评估记录。 |
| `critical_scenarios.csv` | 与关键场景集合使用相同筛选规则，按坐标保留首次发现的实际关键记录。 |
| `search_process.gif`、`search_process.png` | 填充过程，按轮次抽样控制帧数，最终帧包含全部已评估点。 |
| `critical_scenarios.gif`、`critical_scenarios.png` | 已发现关键场景的可视化，集合非空时生成。 |

只执行种子确认不会产生填充阶段文件。自动导出和手动导出调用同一个export_results，元数据中保留两个阶段的信息。

### 离线替换测试数据

此命令会替换固定测试文件并备份旧版本，**与应用无关**。只有明确需要重新准备测试数据时才运行：

```powershell
D:\python311\python.exe tools/generate_csv_datasets.py --overwrite
```

命令支持 `--a-min`、`--a-max`、`--a-step`、`--b-min`、`--b-max`、`--b-step`。离线区域生成器要求网格足够大以构造两个区域；这个限制不适用于只生成内存决策网格的按钮。

## 8. 测试源码逐文件说明

`tests/`是开发验证代码，正常启动main.py不执行这些文件。

| 文件 | 验证内容 |
|---|---|
| `tests/test_csv_dataset.py` | 默认固定测试表的坐标数量、范围和二值查询。 |
| `tests/test_decision_grid.py` | 真实智能体和填充只选择当前稀疏网格节点、结果与固定数据一致、文件内容及修改时间不变；未覆盖坐标阻止算法启动。 |
| `tests/test_export.py` | 配置、强化学习轨迹及动画能导出；只执行确认时不生成填充动画。 |
| `tests/test_query_trajectory.py` | 路径渲染与悬停保留重复访问的完整序号；动画顺序、返回起点和跳转/细化线型正确，输入记录不被修改。 |
| `tests/test_round2_display.py` | 缓存排除与重复评价计数、比例超过100%及零分母、初值筛选、发现轮次、关键场景去重、导航不重置、独立参数与回放。 |
| `tests/test_scenarios.py` | 二维控制器的五场景注册与隔离、场景1评价以及基础网格生成。场景4单独由test_scenario_four_ui.py覆盖。 |
| `tests/test_scenario_one_agent.py` | 无效坐标、不完整数据、实际冻结模型按点查询、动作和边界种子核验、预算、停止保留记录，以及拒绝在其他场景执行模型。 |
| `tests/test_scenario_one_ui.py` | Qt离屏运行下的五场景入口、单点评价、后台任务、阶段衔接、场景切换保留结果、导出、界面文案、只生成网格、最小化与缺失评价提示。 |
| `tests/test_seed_filling.py` | 默认最大化填充与参考脚本逐点一致、种子与数据摘要校验、暂停/继续/停止和保留部分轨迹。 |
| `tests/test_seed_fallback.py` | 实际模型预算耗尽后完整流程及分步流程继续填充；随机点服从当前网格、真实标签和固定随机数种子；最大化/最小化及非目标标签可启动；强化学习初值优先、停止不触发回退、来源导出。 |
| `tests/test_truth_generation.py` | 离线区域生成的连通性及20%近似配额、固定表当前标签分布、配置网格不改文件、网格参数校验及最大化/最小化目标选择。 |

测试中的临时数据和结果使用临时目录。模型可以加载、流程可以跑通，不代表其在当前测试分布上的科学泛化性能已经完成统计评估。

## 9. 当前限制和后续扩展位置

- 当前算法链路为二维、单个填充初始种子，不是任意维度或多种子优化框架。
- 五个场景入口保留，但只有场景1实现模型、评价数据和填充流程。
- 已训练模型固定为63维观测、9个动作；增减决策变量维度需要适配环境和模型，不能只改一个数量参数。
- 二值评价已接入，保留的连续评价枚举和早期数据字段不等于完整的连续优化功能。
- 两个阶段的当前预算/轮数分别管理，尚没有统一的总评价预算。
- 当前决策网格不跨程序重启持久化；运行导出保存当次网格。
- 原脚本、MAT加载器和非强化学习实验保留用于来源核验或兼容，不能把所有“没有独立按钮”的模块都当作无用文件。

常见修改对应位置：

| 需求 | 首先查看 |
|---|---|
| 改输入框小数位、按钮、布局 | `app/ui/main_window.py`；表格格式另看result_model.py。 |
| 改默认决策范围或节点上限 | `app/core/decision_grid.py`；界面初始控件值在main_window.py中，构造后会从场景配置同步。 |
| 改当前固定数据评价接口 | `app/scenarios/scenario_one.py`、`app/services/csv_dataset.py`。 |
| 调整模型加载、确认方式或观测适配 | `app/integrations/case2_agent.py`及原agents/envs代码。 |
| 调整填充邻域、每轮候选数或停止规则 | `app/algorithms/seed_filling.py`；新增配置字段放models.py，界面在main_window.py接入。 |
| 新增场景2、3、5的实际实现 | 在scenarios新增场景并更新registry，按需扩展Worker的算法分派；不要将场景1模型直接套用到其他场景。 |
| 改导出字段或目录 | `app/services/export_service.py`。 |
| 改动画外观或帧采样 | `app/services/animation_service.py`。 |

本说明按当前实际存在的文件编写，已移除旧模拟算法、旧地图和旧场景数据等已删除文件的过期清单。后续修改代码职责时，应同步更新这里的对应说明。

## 10. 第二轮界面调整与统计约定

参数配置分为决策变量、初值生成算法参数、搜索子算法参数；默认网格仍来自项目测试配置，不宣称是实际仿真平台默认值。“应用”只校验并提交网格，最大化/最小化及算法参数在各场景ExperimentConfig中独立保存于当前会话。

运行控制集中单次试验、两阶段启动、完整试验、暂停/继续/停止/重置及导出。运行任务的暂停与过程图的“暂停回放”分别作用于业务执行和可见历史切片。完整流程不要求先做单次试验。

两张过程图各自显示真实进度：强化学习按非缓存实际查询数/查询预算，填充按已执行轮数/迭代上限，提前完成不会伪造100%进度。图例位于图下，回放不修改原始顺序和数据。首次出现的初始化复验记在填充第1轮，后续轮次使用算法原始decision值。

二值初值集合只显示已确认标签1端点；最小化时仍按原算法选标签0端点用于填充，0端点继续保留在seed_points.csv和完整过程数据中。初值表不将查询编号冒充发现轮次；起始查询属于第0次决策。关键场景表的序号为展示序号，发现轮次是首次关键记录的原始轮次；单次试验没有算法轮次，显示—。

统计范围是当前场景、当前快照：重新执行初值生成/完整试验会建立新快照；单独重跑填充沿用强化学习记录并替换旧填充记录；单次试验追加到当前快照。切换导航页不会重置，切换场景会恢复对应快照与参数。以上统计规则同时写入导出run_metadata.json的display_statistics。

尚待确认：GFB在当前代码中没有定义；成功/失败与二值标签的对应关系未提供；实际平台默认参数及查询接口未接入；连续评价功能尚未实现。五场景入口保留，场景4已接入独立五维页面，2、3、5仍待配置，不套用场景1模型。详见[第二轮修改报告](docs/round2_changes.md)。

初始点回退：填充优先取强化学习确认的目标端点（最大化取1，最小化取0）。未找到时，在当前决策网格中直接随机抽取一个节点，然后调用评价接口获得真实标签；不读取标签筛选初始点。即使随机点不属于目标标签，仍从该点开始，继续原有局部扩展与全局探索。随机初始点的source为random_grid，首条填充记录kind为random_initial；元数据保留强化学习原终止原因和填充初始点来源。初值集合继续遵循原有二值标签1筛选规则，随机点标签为0时仍保留于完整过程及seed_points.csv。固定随机种子可复现选择；界面标签已简化为“随机种子”。

## 11. UI专项视觉优化

下方三个数据表按完整显示10行记录设置最小高度，另外预留表头、标签栏与横向滚动条空间；记录更多时仍可使用表内滚动条，窗口不足时滚动右侧工作区。

按参考图统一深蓝、青蓝与白色文字：固定顶部装饰标题栏及左侧导航；顶部三卡片使用44:32:24宽度伸缩因子，两个过程卡片等宽等高；右侧竖向布局使用42:40:18伸缩因子，结合控件最小尺寸适配。两张网格图按后续要求加高，空间不足时保持右侧纵向滚动，左侧导航固定。

输入框、普通按钮、导航按钮、进度条、标签页、表头和滚动条统一样式；图例、参数内容、业务状态及交互不变。过程图最小高度为280逻辑像素，并允许随窗口增高。窗口初始大小按当前显示器可用区域收敛，不改无边框窗口。完整截图、150%高DPI截图和桌面验收截图保存在output/round2/ui_optimization/。详见[UI专项优化报告](docs/ui_visual_optimization.md)。

