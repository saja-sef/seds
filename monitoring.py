"""Inference logging: every query goes to a local JSONL file and, if configured, to W&B."""
import json
import os
import threading
import time
import uuid
from collections import deque
from pathlib import Path

import numpy as np

from common import NUMERIC

LOG_FILE = Path(__file__).parent / "logs" / "inference.jsonl"


class Monitor:
    def __init__(self, project, reference, ref_score_mean):
        self.reference, self.ref_score_mean = reference, ref_score_mean
        self.recent = deque(maxlen=200)
        self.lock = threading.Lock()
        self.run = None
        self.feedback = {"up": 0, "down": 0}
        LOG_FILE.parent.mkdir(exist_ok=True)
        if os.getenv("WANDB_API_KEY") or os.getenv("WANDB_MODE"):
            try:
                import wandb
                self.wandb = wandb
                self.run = wandb.init(project=project, job_type="inference", name=f"app-{int(time.time())}")
            except Exception as exc:  # the app must keep working if W&B is down
                print("W&B logging disabled:", exc)

    def _write(self, record, metrics):
        with self.lock:
            with LOG_FILE.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=str) + "\n")
            if self.run:
                try:
                    self.run.log(metrics)
                except Exception as exc:
                    print("W&B log failed:", exc)

    def drift(self):
        """Shift of the recent inputs/scores from training, in training standard deviations."""
        out = {}
        for col in NUMERIC:
            values = [r["inputs"][col] for r in self.recent if not np.isnan(r["inputs"][col])]
            std = self.reference[col]["std"]
            if values and std:
                out[col] = float((np.mean(values) - self.reference[col]["mean"]) / std)
        if self.recent:
            out["score"] = float(np.mean([r["probability"] for r in self.recent]) - self.ref_score_mean)
        return out

    def prediction(self, inputs, probability, latency_ms):
        pid = uuid.uuid4().hex[:10]
        record = {"type": "prediction", "id": pid, "time": time.time(), "inputs": inputs,
                  "probability": probability, "latency_ms": latency_ms}
        self.recent.append(record)
        metrics = {"inference/probability": probability, "inference/latency_ms": latency_ms,
                   "inference/count": len(self.recent)}
        metrics.update({f"input/{k}": v for k, v in inputs.items()})
        metrics.update({f"drift/{k}": v for k, v in self.drift().items()})
        if self.run:
            metrics["inference/score_histogram"] = self.wandb.Histogram(
                [r["probability"] for r in self.recent])
        self._write(record, metrics)
        return pid

    def rate(self, pid, value):
        with self.lock:
            self.feedback[value] += 1
        total = sum(self.feedback.values())
        self._write({"type": "feedback", "id": pid, "value": value, "time": time.time()},
                    {"feedback/up": self.feedback["up"], "feedback/down": self.feedback["down"],
                     "feedback/satisfaction": self.feedback["up"] / total})
