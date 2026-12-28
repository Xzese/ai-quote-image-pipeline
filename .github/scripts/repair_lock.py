"""Build a candidate hash lock from published fixes and the repository pins."""

import json
from pathlib import Path
import re
import subprocess
import sys

from packaging.utils import canonicalize_name
from packaging.version import Version

INPUTS = ["requirements-dev.txt", "requirements.txt"]


def fixes(report):
    updates = {}
    for dep in report["dependencies"]:
        if dep.get("skip_reason"):
            raise ValueError("Cannot repair an incomplete audit")
        if not dep["vulns"]:
            continue
        name = canonicalize_name(dep["name"], validate=True)
        current = Version(dep["version"])
        floors = []
        for advisory in dep["vulns"]:
            candidates = [Version(v) for v in advisory["fix_versions"]]
            stable = [
                v
                for v in candidates
                if v > current and not v.is_prerelease and not v.is_devrelease
            ]
            if not stable:
                raise ValueError(
                    f"{name}: no stable fix for {advisory['id']}. Manual review required."
                )
            floors.append(min(stable))
        updates[name] = max(floors)
    return updates


def update_pins(text, updates):
    def replace(match):
        name, pin = match.groups()
        target = updates.get(canonicalize_name(name))
        return f"{name}=={target}" if target and target > Version(pin) else match[0]

    return re.sub(r"(?<![\w.-])([\w.-]+)==([\w.+!-]+)", replace, text)


def repair(report):
    updates = fixes(report)
    for filename in [*INPUTS, "pyproject.toml"]:
        path = Path(filename)
        path.write_text(update_pins(path.read_text(), updates))
    # Retain unaffected pins. Resolve patched transitive dependencies explicitly.
    command = [
        sys.executable,
        "-m",
        "piptools",
        "compile",
        "--allow-unsafe",
        "--generate-hashes",
        "--no-emit-index-url",
        "--strip-extras",
        "--output-file=requirements-lock.txt",
    ]
    for name, version in sorted(updates.items()):
        command.extend(["--upgrade-package", f"{name}>={version}"])
    subprocess.run([*command, *INPUTS], check=True)


if __name__ == "__main__":
    repair(json.loads(Path(sys.argv[1]).read_text()))
