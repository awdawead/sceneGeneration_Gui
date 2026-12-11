from enum import Enum


class EvaluationMode(str, Enum):
    CONTINUOUS = "连续评价"
    BINARY = "二值评价"


class ObjectiveDirection(str, Enum):
    MAXIMIZE = "最大化"
    MINIMIZE = "最小化"


class RunState(str, Enum):
    IDLE = "空闲"
    SEED_RUNNING = "强化学习初值生成中"
    SEED_READY = "初值已生成"
    SEARCH_RUNNING = "种子填充场景优化中"
    PAUSED = "已暂停"
    COMPLETED = "已完成"
    STOPPED = "已停止"
    ERROR = "异常"
