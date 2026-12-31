"""Run a release review candidate and require every selected assertion to execute."""

import argparse
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
FEATURES = (
    "M01 M04 M05 M07 M11 M12 M13 M14 M16 F04 F06 F10 F13 F14b F16 F19 F25".split()
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feature", choices=FEATURES)
    parser.add_argument("--junitxml", required=True, type=Path)
    args = parser.parse_args()
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "python"), str(ROOT / "test"), env.get("PYTHONPATH", "")]
    )
    with TemporaryDirectory() as directory:
        xml = Path(directory) / "result.xml"
        rc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-ra",
                str(ROOT / "test/manual/ppu/release_v101"),
                "-k",
                args.feature,
                f"--junitxml={xml}",
            ],
            env=env,
        ).returncode
        if xml.exists():
            args.junitxml.write_bytes(xml.read_bytes())
        if rc:
            return rc
        cases = ET.parse(xml).findall(".//testcase")
        if not cases or any(c.find("skipped") is not None for c in cases):
            parser.exit(
                1, f"{args.feature}: missing prerequisites or no executed assertions\n"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
