"""Qt delivery and cooperative control, separate from the CLI algorithms."""

from threading import Condition
from time import monotonic
from PyQt6.QtCore import QThread, pyqtSignal
from ..runner import run


class Stopped(Exception):
    pass


class Worker(QThread):
    update_ready = pyqtSignal(str, object)

    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.condition = Condition()
        self.paused = self.stopping = False
        self.batch = []
        self.result = None
        self.error = None
        self.deadline = 0

    def control(self, paused=False, stop=False):
        with self.condition:
            self.paused = paused
            self.stopping |= stop
            self.condition.notify_all()

    def flush(self):
        if self.batch:
            self.update_ready.emit("queries", self.batch)
            self.batch = []

    def checkpoint(self):
        with self.condition:
            while not self.stopping:
                if self.paused:
                    self.flush()
                    self.condition.wait()
                else:
                    delay = self.deadline - monotonic()
                    if delay <= 0:
                        return
                    self.condition.wait(delay)
            raise Stopped()

    def progress(self, stage, data, step):
        if stage not in ("rl", "fill"):
            self.flush()
            self.update_ready.emit(stage, data)
            return
        self.batch.append(dict(data, stage=stage, round=step))
        if stage == "rl" or step == 1 or len(self.batch) >= 96:
            self.flush()
            self.deadline = monotonic() + (0.055 if stage == "rl" else 0.032)

    def run(self):
        try:
            self.checkpoint()
            self.result = run(**self.kwargs, checkpoint=self.checkpoint, progress=self.progress)
        except Stopped:
            pass
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self.flush()
