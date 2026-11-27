"""Single-command local launcher for both the MCP server and FastAPI backend."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] launcher: %(message)s",
)
logger = logging.getLogger("launcher")


def wait_for_mcp(health_url: str, timeout_s: float = 30.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            resp = httpx.get(health_url, timeout=2.0)
            if resp.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def main() -> None:
    settings = get_settings()
    python_exe = sys.executable

    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT)

    logger.info("Starting standalone MCP Server on %s", settings.effective_mcp_url)
    mcp_proc = subprocess.Popen(
        [python_exe, "-m", "app.mcp.server"],
        cwd=str(PROJECT_ROOT),
        env=env,
    )

    health_url = f"http://{settings.mcp_host}:{settings.mcp_port}/health"
    if wait_for_mcp(health_url, timeout_s=30.0):
        logger.info("MCP Server is healthy at %s", health_url)
    else:
        logger.warning("MCP Server did not respond to %s within 30s; continuing startup.", health_url)

    logger.info("Starting FastAPI UI & Orchestrator on http://%s:%s", settings.host, settings.port)
    api_proc = subprocess.Popen(
        [
            python_exe,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            settings.host,
            "--port",
            str(settings.port),
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
    )

    def shutdown(*_args: object) -> None:
        logger.info("Shutting down FastAPI and MCP Server...")
        for proc in (api_proc, mcp_proc):
            if proc.poll() is None:
                proc.terminate()
        for proc in (api_proc, mcp_proc):
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    while True:
        if api_proc.poll() is not None:
            logger.error("FastAPI process exited with code %s", api_proc.returncode)
            shutdown()
        if mcp_proc.poll() is not None:
            logger.error("MCP Server process exited with code %s", mcp_proc.returncode)
            shutdown()
        time.sleep(1.0)


if __name__ == "__main__":
    main()
