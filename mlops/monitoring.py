"""In-process counter, gauge and latency distribution; reset on process restart."""
from collections import deque
from threading import Lock
import numpy as np
class Monitor:
    def __init__(self):
        self.lock=Lock(); self.total_predictions=0; self.total_errors=0
        self.cancel_flags=deque(maxlen=100); self.latencies=deque(maxlen=10000)
    def record(self, endpoint, latency_ms, flag=None):
        with self.lock:
            self.total_predictions += 1; self.latencies.append(float(latency_ms))
            if endpoint == '/predict/cancel-risk': self.cancel_flags.append(bool(flag))
    def record_error(self):
        with self.lock: self.total_errors += 1
    def snapshot(self):
        with self.lock:
            a=np.asarray(self.latencies,dtype=float)
            return {'counter': {'total_predictions':self.total_predictions,'total_errors':self.total_errors},
                    'gauge': {'last_100_cancel_flag_share':float(np.mean(self.cancel_flags)) if self.cancel_flags else 0.0},
                    'latency_ms': {'count':int(len(a)), 'p50':float(np.percentile(a,50)) if len(a) else 0.0,
                                   'p95':float(np.percentile(a,95)) if len(a) else 0.0,
                                   'p99':float(np.percentile(a,99)) if len(a) else 0.0}}
MONITOR=Monitor()
