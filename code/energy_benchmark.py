"""GPU energy measurement with NVML.

`EnergyMeter` measures the energy of the wrapped code:
  1. Preferred: the cumulative board energy counter
     (nvmlDeviceGetTotalEnergyConsumption, mJ; Volta and newer, e.g. A100).
  2. Fallback: a background thread samples nvmlDeviceGetPowerUsage every
     `interval_s` seconds and integrates P(t) dt with the trapezoidal rule.
The method used is stored in `energy_method`. Without NVML/CUDA the energy is NaN.
"""
import threading
import time

import numpy as np

try:
    import pynvml
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False


def estimate_co2_grams(energy_kwh, grid_ci=320.0, pue=1.0):
    return float(energy_kwh * pue * grid_ci)


class EnergyMeter:
    def __init__(self, device="cuda", gpu_index=0, interval_s=0.5):
        self.device = device
        self.gpu_index = gpu_index
        self.interval_s = interval_s
        self.result = {}
        self._handle = None
        self._samples = []
        self._stop = threading.Event()
        self._thread = None
        self._use_counter = False

    def _sampler(self):
        while not self._stop.is_set():
            try:
                p_w = pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
                self._samples.append((time.perf_counter(), p_w))
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self):
        self._t0 = time.perf_counter()
        if not (NVML_AVAILABLE and self.device == "cuda"):
            return self
        try:
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            try:
                self._e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)  # mJ
                self._use_counter = True
            except Exception:
                self._use_counter = False
            # sampling always runs: gives mean/peak power even with the counter
            self._thread = threading.Thread(target=self._sampler, daemon=True)
            self._thread.start()
        except Exception as exc:  # NVML present but unusable
            self._handle = None
            self.result["energy_status"] = f"NVML init failed: {exc}"
        return self

    def __exit__(self, *exc):
        elapsed = time.perf_counter() - self._t0
        self.result.update({"elapsed_s": float(elapsed)})
        if self._handle is None:
            self.result.update({
                "energy_j": float("nan"),
                "mean_power_w": float("nan"),
                "peak_power_w": float("nan"),
                "energy_method": self.result.get("energy_status", "unavailable (no NVML/CUDA)"),
            })
            return False
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        energy_j = float("nan")
        method = "unavailable"
        if self._use_counter:
            try:
                e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)
                energy_j = (e1 - self._e0) / 1000.0
                method = "NVML total energy counter"
            except Exception:
                self._use_counter = False
        powers = np.array([p for _, p in self._samples], dtype=float)
        if not self._use_counter and len(self._samples) >= 2:
            t = np.array([s[0] for s in self._samples], dtype=float)
            energy_j = float(np.trapezoid(powers, t)) if hasattr(np, "trapezoid") else float(np.trapz(powers, t))
            # extend to the full window with the mean power
            energy_j += float(powers.mean()) * max(0.0, elapsed - (t[-1] - t[0]))
            method = f"NVML power sampling ({self.interval_s}s)"
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
        self.result.update({
            "energy_j": float(energy_j),
            "mean_power_w": float(powers.mean()) if len(powers) else float("nan"),
            "peak_power_w": float(powers.max()) if len(powers) else float("nan"),
            "energy_method": method,
        })
        return False


def energy_summary(meter_result, grid_ci=320.0, pue=1.0, prefix="train"):
    e_j = meter_result.get("energy_j", float("nan"))
    kwh = e_j / 3.6e6 if e_j == e_j else float("nan")
    return {
        f"{prefix}_energy_kwh": kwh,
        f"{prefix}_co2_g": estimate_co2_grams(kwh, grid_ci, pue) if kwh == kwh else float("nan"),
        f"{prefix}_mean_power_w": meter_result.get("mean_power_w", float("nan")),
        f"{prefix}_energy_method": meter_result.get("energy_method", "unavailable"),
    }
