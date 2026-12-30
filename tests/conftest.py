import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

REAL_DATA_ROOT = ROOT / "Hackathon"
EDGE_CASE_DATA_ROOT = ROOT / "tests" / "fixtures" / "edge_case_data"


@pytest.fixture(scope="session")
def real_data_root() -> Path:
    return REAL_DATA_ROOT


@pytest.fixture(scope="session")
def edge_case_data_root() -> Path:
    return EDGE_CASE_DATA_ROOT


@pytest.fixture(scope="session")
def real_pipeline():
    from src.task1_analytics import run_pipeline

    return run_pipeline(data_root=REAL_DATA_ROOT, write_outputs=False)


@pytest.fixture(scope="session")
def orchestrator():
    from src.task3_agents import MultiAgentOrchestrator

    return MultiAgentOrchestrator(write_outputs=False)


@pytest.fixture(scope="session")
def api_client():
    from fastapi.testclient import TestClient
    from api.index import app

    return TestClient(app)
