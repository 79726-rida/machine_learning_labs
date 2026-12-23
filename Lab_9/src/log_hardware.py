import os
import platform
import subprocess

from common import RESULTS_DIR


def sysctl(name):
    try:
        return subprocess.check_output(["sysctl", "-n", name]).decode().strip()
    except Exception:
        return "unknown"


if __name__ == "__main__":
    lines = [
        f"platform: {platform.platform()}",
        f"machine: {platform.machine()}",
        f"cpu_brand: {sysctl('machdep.cpu.brand_string')}",
        f"physical_cores: {sysctl('hw.physicalcpu')}",
        f"logical_cores: {sysctl('hw.logicalcpu')}",
        f"performance_cores: {sysctl('hw.perflevel0.physicalcpu')}",
        f"efficiency_cores: {sysctl('hw.perflevel1.physicalcpu')}",
        f"memory_bytes: {sysctl('hw.memsize')}",
    ]
    for l in lines:
        print(l)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(f"{RESULTS_DIR}/hardware.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
