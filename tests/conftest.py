import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(scope="session")
def sample_tables():
    from ingestion.sample_data_generator import generate_all

    return generate_all()
