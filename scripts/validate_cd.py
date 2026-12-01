from pathlib import Path

import yaml

path = Path(".github/workflows/cd.yml")
workflow = yaml.safe_load(path.read_text(encoding="utf-8"))

assert "jobs" in workflow
assert "publish-serving-image" in workflow["jobs"]
assert "deploy-vm2" in workflow["jobs"]

deploy = workflow["jobs"]["deploy-vm2"]

assert deploy["needs"] == "publish-serving-image"
assert deploy["runs-on"] == ["self-hosted", "linux", "vm2"]

print("YAML structure OK")
