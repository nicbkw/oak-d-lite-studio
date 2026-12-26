#!/usr/bin/env python3
import os
import sys
import subprocess

import oak_device


def main():
    print("=" * 60)
    print("       Luxonis OAK-D Lite Automated Test Suite")
    print("=" * 60)

    # 1. Boot check
    print("\n[+] Checking OAK-D Lite USB status...")
    if not oak_device.boot_device():
        print("[-] ERROR: Could not boot device. Ensure device is plugged in and shared with Linux.")
        sys.exit(1)

    print("[+] Device operational in High-Speed mode.")

    # 2. Run pytest suite with real-time output
    print("\n[+] Running hardware verification and pipeline test suite...\n")
    env = dict(os.environ, PYTHONPATH=".")
    cmd = [".venv/bin/pytest", "-v", "-s", "tests/test_oak.py"]
    ret = subprocess.run(cmd, env=env)

    if ret.returncode == 0:
        print("\n" + "=" * 60)
        print("   >>> SUCCESS: ALL OAK-D LITE HARDWARE TESTS PASSED <<<")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print(f"   >>> FAIL: Tests exited with code {ret.returncode} <<<")
        print("=" * 60)

    sys.exit(ret.returncode)


if __name__ == "__main__":
    main()
