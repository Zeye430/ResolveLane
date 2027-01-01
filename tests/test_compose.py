"""compose.yaml passes the settings that matter to the services that act on them."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(shutil.which("docker") is None, reason="needs the docker CLI")


def compose_config(tmp_path: Path, **variables: str) -> dict:
    env_file = tmp_path / "compose.env"
    env_file.write_text("")
    environ = {key: value for key, value in os.environ.items()
               if not key.startswith(("RESOLVELANE_", "LANGFUSE_", "ANTHROPIC_"))}
    environ |= {"RESOLVELANE_API_TOKENS": "{}", **variables}
    result = subprocess.run(
        ["docker", "compose", "--project-directory", str(ROOT), "--env-file", str(env_file),
         "config", "--format", "json"],
        env=environ, capture_output=True, text=True, timeout=60, check=True)
    return json.loads(result.stdout)


def test_the_payment_kill_switch_reaches_the_worker(tmp_path):
    config = compose_config(tmp_path, RESOLVELANE_PAYMENTS="paused")

    assert config["services"]["worker"]["environment"]["RESOLVELANE_PAYMENTS"] == "paused"


def test_payments_are_on_by_default(tmp_path):
    config = compose_config(tmp_path)

    assert config["services"]["worker"]["environment"].get("RESOLVELANE_PAYMENTS", "") == ""


def test_the_p1_services_are_wired(tmp_path):
    services = compose_config(tmp_path)["services"]
    assert services["order-sim"]["environment"]["RESOLVELANE_ORDER_SIM_PUBLISHES"] == "true"
    assert services["consumer"]["environment"]["RESOLVELANE_ORDER_SIM_URL"] == "http://order-sim:8000"
    assert services["worker"]["environment"]["RESOLVELANE_ORDER_SIM_URL"] == "http://order-sim:8000"
    assert services["api"]["environment"]["RESOLVELANE_WORKFLOW_AGENT"] == "scripted"
    assert "consumer" in (ROOT / "scripts" / "scale.sh").read_text()
