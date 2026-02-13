# ML-Master Test Suite

This directory contains the test suite for ML-Master with **133 tests** covering core functionality.

## Test Coverage

| Module | Coverage |
|--------|----------|
| `search/node.py` | 89% |
| `search/journal.py` | 78% |
| `search/mcts_node.py` | 77% |
| `utils/serialize.py` | 97% |
| `utils/response.py` | 82% |
| `utils/metric.py` | 77% |

## Quick Start

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest tests/test_metric.py

# Run specific test class
pytest tests/test_node.py::TestMCTSNode

# Run specific test
pytest tests/test_metric.py::TestMetricValue::test_comparison_maximize_greater
```

## Test Organization

```
tests/
├── conftest.py                    # Shared fixtures and configuration
├── test_metric.py                 # Tests for utils/metric.py
├── test_node.py                   # Tests for search/node.py and search/mcts_node.py
├── test_journal.py                # Tests for search/journal.py
├── test_serialize.py              # Tests for utils/serialize.py (checkpoint functionality)
├── test_response.py               # Tests for utils/response.py
└── test_checkpoint_integration.py # Integration tests for checkpoint/resume
```

## Running Tests with Coverage

```bash
# Install coverage if needed
pip install pytest-cov

# Run with coverage report
pytest --cov=utils --cov=search --cov=agent --cov-report=term-missing

# Generate HTML coverage report
pytest --cov=utils --cov=search --cov=agent --cov-report=html
# Open htmlcov/index.html in browser
```

## Test Markers

Tests are organized with markers for selective running:

```bash
# Run only unit tests (fast, no external dependencies)
pytest -m unit

# Run only integration tests
pytest -m integration

# Skip slow tests
pytest -m "not slow"
```

## Writing New Tests

1. Create a new test file in `tests/` following the naming convention `test_*.py`
2. Use fixtures from `conftest.py` when possible
3. Group related tests in classes prefixed with `Test`
4. Name test functions with `test_` prefix

### Example Test Structure

```python
import pytest
from utils.metric import MetricValue

class TestMetricValue:
    """Tests for MetricValue class."""
    
    def test_create_metric_value(self):
        """Test creating a basic metric value."""
        metric = MetricValue(value=0.85, maximize=True)
        assert metric.value == 0.85
        assert metric.maximize == True
    
    def test_comparison(self, mock_metric_value):
        """Using a fixture from conftest.py."""
        other = MetricValue(value=0.9, maximize=True)
        assert other > mock_metric_value
```

### Available Fixtures

From `conftest.py`:
- `temp_dir` - Temporary directory for test artifacts (auto-cleanup)
- `sample_code` - Sample Python code string
- `sample_plan` - Sample plan text
- `mock_metric_value` - MetricValue instance
- `mock_worst_metric` - WorstMetricValue instance
- `mock_node` - Node instance
- `mock_mcts_node` - MCTSNode instance
- `mock_journal` - Journal with 3 nodes (root, draft, improved)

## Continuous Integration

Tests are configured to run via pytest with these default options (from `pyproject.toml`):
- Verbose output (`-v`)
- Short tracebacks (`--tb=short`)
- Show extra test summary for all except passed (`-ra`)
- Strict markers (`--strict-markers`)
