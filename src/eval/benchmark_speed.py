import platform, time
from pathlib import Path
import numpy as np, pandas as pd, torch

KEY = ["method", "device", "lr_size"]          # one row per (method, device, size)


def _hardware(device):
    """Name of the machine that produced the timing (GPU name or CPU), plus the torch version."""
    if device == "cuda":
        name = torch.cuda.get_device_name(0)
    else:
        name = platform.processor() or platform.machine() or "cpu"
    return {"hardware": name, "torch": torch.__version__.split("+")[0]}


@torch.no_grad()
def benchmark(name, model, sizes=((64, 64), (256, 256)), device=None, warmup=10, runs=50):
    """Latency (ms), peak GPU memory (MB) and parameters for a given LR input size.

    device=None picks the GPU if there is one, otherwise the CPU. If "cuda" is asked
    on a machine without a GPU (e.g. a laptop), the measure is skipped (empty table)
    instead of crashing the notebook.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        print(f"[benchmark] pas de GPU : mesure GPU de '{name}' ignoree")
        return pd.DataFrame(columns=KEY)
    model = model.to(device).eval()
    cuda = device == "cuda"
    n_params = sum(p.numel() for p in model.parameters())
    hw = _hardware(device)
    rows = []
    for h, w in sizes:
        x = torch.rand(1, 3, h, w, device=device)
        if cuda:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        for _ in range(warmup): model(x)
        times = []
        for _ in range(runs):
            if cuda: torch.cuda.synchronize()
            t0 = time.perf_counter(); model(x)
            if cuda: torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
        rows.append({
            "method": name, "device": device, "lr_size": f"{h}x{w}",
            "ms_median": round(float(np.median(times)), 3),
            "ms_std": round(float(np.std(times)), 3),
            "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else float("nan"),
            "params_m": round(n_params / 1e6, 3),
            "runs": runs, **hw,
        })
    return pd.DataFrame(rows)


def save_speed(new, path="results/tables/speed_all.csv"):
    """Add timings to the CSV. A row with the same (method, device, lr_size) is
    replaced, never duplicated, so a cell can be re-run safely."""
    frames = new if isinstance(new, list) else [new]
    frames = [d for d in frames if len(d)]                # drop skipped (empty) measures
    new = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=KEY)
    path = Path(path)
    if path.exists():
        old = pd.read_csv(path)
        merged = pd.concat([old, new], ignore_index=True).drop_duplicates(KEY, keep="last")
    else:
        merged = new.drop_duplicates(KEY, keep="last")
    path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(path, index=False)
    return merged.reset_index(drop=True)
