"""Wall time and sampled RSS for M0 stages (not exact allocator peaks)."""
from contextlib import contextmanager
import threading
import time

import psutil


class StageProfiler:
    def __init__(self, device='cpu'):
        self.device = device
        self.records = []

    @contextmanager
    def stage(self, name):
        import torch
        cuda = torch.device(self.device).type == 'cuda'
        if cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        process = psutil.Process()
        rss = [process.memory_info().rss]
        stop = threading.Event()
        def sample():
            while not stop.wait(.02):
                rss.append(process.memory_info().rss)
        thread = threading.Thread(target=sample, daemon=True)
        thread.start()
        started = time.perf_counter()
        status = 'failed'
        try:
            yield
            status = 'completed'
        finally:
            if cuda:
                torch.cuda.synchronize(self.device)
            elapsed = time.perf_counter() - started
            stop.set()
            thread.join()
            rss.append(process.memory_info().rss)
            self.records.append({
                'stage': name, 'status': status, 'wall_seconds': elapsed,
                'rss_sampled_peak_bytes': max(rss), 'rss_sample_interval_seconds': .02,
                'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(self.device) if cuda else None,
                'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved(self.device) if cuda else None})
