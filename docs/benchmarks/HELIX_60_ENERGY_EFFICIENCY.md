# Helix Runtime 6.0 — Energy & Power Efficiency

## 1. Telemetry Implementation (`src/telemetry/energy.{h,c}`)
- **Intel RAPL:** reads `/sys/class/powercap/intel-rapl:0/energy_uj` (microjoules).
- **NVIDIA NVML:** optional `dlopen("libnvidia-ml.so.1")` query (`nvmlDeviceGetTotalEnergyConsumption`, `nvmlDeviceGetPowerUsage`).
- **AMD/Intel DRM `hwmon`:** reads `/sys/class/drm/card*/device/hwmon/hwmon*/power1_average` (microwatts).
- **Strict honesty policy:** `helix_energy_diff()` returns `HELIX_ERR_UNSUPPORTED` (`measured = 0`) when no accessible hardware counter exists; it **never** substitutes rated TDP for measured power.

## 2. Host Measurement Status (`2026-12-29`)
| Counter | Probe Result |
|---|---|
| `intel_rapl` | **`permission_denied`** (`-r-------- root:root /sys/class/powercap/intel-rapl:0/energy_uj`) |
| `nvidia_nvml` | **`libnvidia-ml_not_found`** |
| `drm_hwmon` | **`not_present`** |

**Measured Joules / token, Watts, tokens / Joule, and $/M tokens:** **NOT MEASURED** on this non-root laptop session. Re-run with root/CAP_SYS_RAWIO RAPL access or on an NVIDIA host with NVML to capture real values.
