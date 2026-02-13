"""
Tests for utils/metric.py - Metric value functionality.
"""
import pytest
from utils.metric import MetricValue, WorstMetricValue


class TestMetricValue:
    """Tests for MetricValue class."""
    
    def test_create_metric_value(self):
        """Test creating a basic metric value."""
        metric = MetricValue(value=0.85, maximize=True)
        
        assert metric.value == 0.85
        assert metric.maximize == True
    
    def test_create_minimize_metric(self):
        """Test creating a metric that should be minimized."""
        metric = MetricValue(value=0.15, maximize=False)
        
        assert metric.value == 0.15
        assert metric.maximize == False
    
    def test_metric_value_none(self):
        """Test metric with None value."""
        metric = MetricValue(value=None, maximize=True)
        
        assert metric.value is None
    
    def test_comparison_maximize_greater(self):
        """Test comparison when maximizing - higher is better."""
        metric1 = MetricValue(value=0.9, maximize=True)
        metric2 = MetricValue(value=0.8, maximize=True)
        
        assert metric1 > metric2
        assert metric2 < metric1
    
    def test_comparison_minimize_greater(self):
        """Test comparison when minimizing - lower is better."""
        metric1 = MetricValue(value=0.1, maximize=False)
        metric2 = MetricValue(value=0.2, maximize=False)
        
        # When minimizing, lower value is "greater" (better)
        assert metric1 > metric2
        assert metric2 < metric1
    
    def test_comparison_equal(self):
        """Test equality comparison."""
        metric1 = MetricValue(value=0.5, maximize=True)
        metric2 = MetricValue(value=0.5, maximize=True)
        
        assert metric1 == metric2
    
    def test_comparison_with_none(self):
        """Test comparison when one value is None."""
        metric1 = MetricValue(value=0.5, maximize=True)
        metric2 = MetricValue(value=None, maximize=True)
        
        # Non-None should be greater than None
        assert metric1 > metric2
        assert metric2 < metric1


class TestWorstMetricValue:
    """Tests for WorstMetricValue class."""
    
    def test_worst_metric_is_worst(self):
        """Test that WorstMetricValue is always less than any real metric."""
        worst = WorstMetricValue()
        good = MetricValue(value=0.5, maximize=True)
        
        assert good > worst
        assert worst < good
    
    def test_worst_metric_vs_zero(self):
        """Test WorstMetricValue is worse than zero."""
        worst = WorstMetricValue()
        zero = MetricValue(value=0.0, maximize=True)
        
        assert zero > worst
    
    def test_worst_metric_vs_negative(self):
        """Test WorstMetricValue is worse than negative values."""
        worst = WorstMetricValue()
        negative = MetricValue(value=-100.0, maximize=True)
        
        assert negative > worst
    
    def test_worst_metric_equality(self):
        """Test two WorstMetricValue instances are equal."""
        worst1 = WorstMetricValue()
        worst2 = WorstMetricValue()
        
        # WorstMetricValue should compare as equal to another WorstMetricValue
        assert not (worst1 > worst2)
        assert not (worst1 < worst2)


class TestMetricValueSerialization:
    """Tests for metric value JSON serialization."""
    
    def test_to_dict(self):
        """Test conversion to dictionary."""
        metric = MetricValue(value=0.75, maximize=True)
        
        d = metric.to_dict()
        
        assert "value" in d
        assert "maximize" in d
        assert d["value"] == 0.75
        assert d["maximize"] == True
    
    def test_from_dict(self):
        """Test creation from dictionary."""
        d = {"value": 0.85, "maximize": False}
        
        metric = MetricValue.from_dict(d)
        
        assert metric.value == 0.85
        assert metric.maximize == False
    
    def test_roundtrip(self):
        """Test serialization roundtrip."""
        original = MetricValue(value=0.123456, maximize=True)
        
        d = original.to_dict()
        restored = MetricValue.from_dict(d)
        
        assert restored.value == pytest.approx(original.value)
        assert restored.maximize == original.maximize


class TestMetricValueEdgeCases:
    """Edge case tests for MetricValue."""
    
    def test_very_small_value(self):
        """Test very small metric values."""
        metric = MetricValue(value=1e-10, maximize=True)
        
        assert metric.value == pytest.approx(1e-10)
    
    def test_very_large_value(self):
        """Test very large metric values."""
        metric = MetricValue(value=1e10, maximize=True)
        
        assert metric.value == pytest.approx(1e10)
    
    def test_comparison_close_values(self):
        """Test comparison of very close values."""
        metric1 = MetricValue(value=0.500001, maximize=True)
        metric2 = MetricValue(value=0.500000, maximize=True)
        
        assert metric1 > metric2
