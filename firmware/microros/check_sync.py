#!/usr/bin/env python3
"""Check that the calibration values are the same everywhere.

Harsh tunes HOME_US / MIN_US / MAX_US in src/main.cpp. The micro-ROS firmware,
serialParser.py and the ROS test nodes keep their own copies. Run this after
every calibration change, before flashing the micro-ROS firmware:

    python3 firmware/microros/check_sync.py

Exit code 0 = all match, 1 = something differs (it prints what).
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = {
    "src/main.cpp (Harsh, reference)": ROOT / "firmware/src/main.cpp",
    "microros/main.cpp": ROOT / "firmware/microros/main.cpp",
    "serialParser.py": ROOT / "serial-parser/serialParser.py",
    "ros2 robot_config.py": ROOT / "ros2_ws/src/mini_spot_ros/mini_spot_ros/robot_config.py",
}
ARRAYS = ["HOME_US", "MIN_US", "MAX_US", "SIGN", "SIM_HOME"]
NUMBER = r"[-+]?\d+(?:\.\d+)?"


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"(//|#)[^\n]*", "", text)


def find_array(text, name):
    """values of 'NAME[...] = {..}' (C++) or 'NAME = [..]' (Python), None if missing"""
    m = re.search(rf"\b{name}\s*(?:\[[^\]]*\])?\s*=\s*[\[{{]([^\]}}]*)[\]}}]", text)
    if not m:
        return None
    return [float(v) for v in re.findall(NUMBER, m.group(1))]


def main():
    values = {}
    for label, path in FILES.items():
        if not path.exists():
            print(f"skip  {label}: {path} not found")
            continue
        text = strip_comments(path.read_text())
        values[label] = {name: find_array(text, name) for name in ARRAYS}

    ok = True
    for name in ARRAYS:
        seen = {label: v[name] for label, v in values.items() if v[name] is not None}
        if len(seen) < 2:
            continue
        ref_label, ref = next(iter(seen.items()))
        for label, v in seen.items():
            if v != ref:
                ok = False
                print(f"DIFF  {name}: {label} differs from {ref_label}")
                for i, (a, b) in enumerate(zip(ref, v)):
                    if a != b:
                        print(f"        index {i}: {a:g} vs {b:g}")
                if len(ref) != len(v):
                    print(f"        length {len(ref)} vs {len(v)}")
        if all(v == ref for v in seen.values()):
            print(f"ok    {name} ({len(seen)} files)")
    print("RESULT:", "all in sync" if ok else "OUT OF SYNC, copy Harsh's values from src/main.cpp")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
