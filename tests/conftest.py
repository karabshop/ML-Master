"""
Pytest configuration and shared fixtures for ML-Master tests.
"""
import pytest
import tempfile
import shutil
from pathlib import Path


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test artifacts."""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    # Cleanup after test
    shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture
def sample_code():
    """Sample Python code for testing."""
    return '''
import pandas as pd
import numpy as np

train = pd.read_csv("input/train.csv")
test = pd.read_csv("input/test.csv")

# Simple model
predictions = np.mean(train["target"])
submission = pd.DataFrame({"id": test["id"], "target": predictions})
submission.to_csv("submission/submission.csv", index=False)
'''


@pytest.fixture
def sample_plan():
    """Sample plan text for testing."""
    return "Train a gradient boosting model using LightGBM with 5-fold cross-validation."


@pytest.fixture
def mock_metric_value():
    """Create a mock metric value."""
    from utils.metric import MetricValue
    return MetricValue(value=0.85, maximize=True)


@pytest.fixture
def mock_worst_metric():
    """Create a worst metric value."""
    from utils.metric import WorstMetricValue
    return WorstMetricValue()


@pytest.fixture
def mock_node(sample_code, sample_plan, mock_metric_value):
    """Create a mock Node for testing."""
    from search.node import Node
    return Node(
        code=sample_code,
        plan=sample_plan,
        metric=mock_metric_value,
        is_buggy=False,
    )


@pytest.fixture
def mock_mcts_node(sample_code, sample_plan, mock_metric_value):
    """Create a mock MCTSNode for testing."""
    from search.mcts_node import MCTSNode
    return MCTSNode(
        code=sample_code,
        plan=sample_plan,
        metric=mock_metric_value,
        stage="draft",
        is_buggy=False,
    )


@pytest.fixture
def mock_journal():
    """Create a mock Journal with some nodes."""
    from search.journal import Journal
    from search.mcts_node import MCTSNode
    from utils.metric import MetricValue, WorstMetricValue
    
    journal = Journal()
    
    # Create virtual root
    root = MCTSNode(
        plan="virtual plan",
        code="# virtual code",
        metric=WorstMetricValue(),
        stage="root",
    )
    journal.append(root)
    
    # Create a draft node
    draft = MCTSNode(
        plan="Train XGBoost model",
        code="import xgboost\n# training code",
        metric=MetricValue(value=0.75, maximize=True),
        stage="draft",
        parent=root,
        local_best_node=root,
    )
    journal.append(draft)
    
    # Create an improvement node
    improved = MCTSNode(
        plan="Add feature engineering",
        code="import xgboost\n# improved training code",
        metric=MetricValue(value=0.82, maximize=True),
        stage="improve",
        parent=draft,
        local_best_node=draft,
    )
    journal.append(improved)
    
    return journal
