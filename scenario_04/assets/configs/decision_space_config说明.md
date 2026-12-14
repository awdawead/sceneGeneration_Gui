# 决策空间配置说明

仿真数据或网格变化后，请从标准 CSV 重新生成 decision_space_config.json，不要手工修改。运行命令见工程 README。

| 字段 | 含义 |
| --- | --- |
| dimension | 索引列 i1 至 iN 的数量 N |
| shape | 各维不同索引的数量，按维度排列 |
| num_states | 全部组合数，等于 shape 各项乘积，包含显式不可行组合 |
| num_actions | 每维正负两个方向，共 2 × dimension 个动作 |
| target_label | 搜索目标侧，默认为 1，可通过 --target-label 0 选择另一侧，需配套模型 |
| variables | 按索引列顺序排列的变量描述列表 |
| index | 从零开始的维度编号 |
| generic_name | 通用变量名 x1 至 xN |
| source_column | 标准 CSV 的实际物理变量列名 |
| values | 按离散索引排列的物理值列表，values[0] 对应索引 0，允许不等间距 |
| count | 本维 values 的长度，与 shape 中对应项相等 |
| source_csv | 生成配置时读取的标准 CSV 路径 |

索引列 i1 对应第一个物理变量，i2 对应第二个，依此类推。每个索引必须唯一对应一个有限数值。is_valid 表示组合是否有效，label 表示结果，两者不能混用。

标准表头为 scenario_id、i1…iN、N 个物理列、is_valid、label。固定字段必须保留，物理变量名按任务定义，不能重复、冒用 i 加数字或与查询结果列冲突。各轴从零连续编号，按编号严格升序，可非均匀。组合不重不漏，行顺序不限。

可行行写 1 和真实标签 0/1。显式不可行行写 0，label 推荐空字段，也兼容 0/1 占位但不计入正负例。仍需填写真实轴坐标。不得用此机制代替未完成仿真。可行但未查询是搜索缓存中的状态，CSV 标签不得留空。缺行、越界、全不可行和其他标记均拒绝。

生成报告及验证报告提供 valid_state_count、infeasible_state_count，不要求旧配置新增字段。成功时两者之和等于 num_states。invalid_count 或 invalid_rows 表示格式或取值错误，不代表显式不可行数量。label_ratios 只以可行状态数为分母。失败时统计可能不完整，禁止继续搜索。
