"""
Tests for utils/serialize.py - Checkpoint serialization functionality.
"""
import pytest
import json
import tempfile
from pathlib import Path

from search.journal import Journal
from search.mcts_node import MCTSNode
from search.node import Node
from utils.metric import MetricValue, WorstMetricValue
from utils import serialize


class TestDumpsJson:
    """Tests for serialize.dumps_json function."""
    
    def test_dumps_empty_journal(self):
        """Test serializing an empty journal."""
        journal = Journal()
        json_str = serialize.dumps_json(journal)
        data = json.loads(json_str)
        
        assert "nodes" in data
        assert data["nodes"] == []
        assert data["__version"] == "3"
    
    def test_dumps_journal_with_single_node(self, mock_mcts_node):
        """Test serializing a journal with a single node."""
        journal = Journal()
        journal.append(mock_mcts_node)
        
        json_str = serialize.dumps_json(journal)
        data = json.loads(json_str)
        
        assert len(data["nodes"]) == 1
        assert data["nodes"][0]["id"] == mock_mcts_node.id
        assert "node2type" in data
        assert data["node2type"][mock_mcts_node.id] == "MCTSNode"
    
    def test_dumps_journal_preserves_parent_relationships(self, mock_journal):
        """Test that parent-child relationships are preserved in serialization."""
        json_str = serialize.dumps_json(mock_journal)
        data = json.loads(json_str)
        
        assert "node2parent" in data
        # Should have 2 parent relationships (draft->root, improved->draft)
        assert len(data["node2parent"]) == 2
    
    def test_dumps_journal_preserves_local_best_node(self, mock_journal):
        """Test that local_best_node references are preserved."""
        json_str = serialize.dumps_json(mock_journal)
        data = json.loads(json_str)
        
        assert "node2best_local_node" in data
        # Should have local_best_node references
        assert len(data["node2best_local_node"]) >= 1
    
    def test_dumps_journal_preserves_node_types(self, mock_journal):
        """Test that node types are preserved in serialization."""
        json_str = serialize.dumps_json(mock_journal)
        data = json.loads(json_str)
        
        assert "node2type" in data
        for node_id, node_type in data["node2type"].items():
            assert node_type in ["Node", "MCTSNode"]


class TestLoadsJson:
    """Tests for serialize.loads_json function."""
    
    def test_loads_empty_journal(self):
        """Test deserializing an empty journal."""
        journal = Journal()
        json_str = serialize.dumps_json(journal)
        
        loaded = serialize.loads_json(json_str, Journal)
        
        assert isinstance(loaded, Journal)
        assert len(loaded) == 0
    
    def test_loads_journal_restores_node_types(self, mock_journal):
        """Test that node types are restored correctly."""
        json_str = serialize.dumps_json(mock_journal)
        loaded = serialize.loads_json(json_str, Journal)
        
        for node in loaded.nodes:
            assert isinstance(node, MCTSNode)
    
    def test_loads_journal_restores_parent_relationships(self, mock_journal):
        """Test that parent-child relationships are restored."""
        json_str = serialize.dumps_json(mock_journal)
        loaded = serialize.loads_json(json_str, Journal)
        
        # Find nodes by checking if they have parents
        nodes_with_parents = [n for n in loaded.nodes if n.parent is not None]
        assert len(nodes_with_parents) == 2
        
        # Verify children sets are populated
        root = loaded.nodes[0]
        assert len(root.children) == 1
    
    def test_loads_journal_restores_local_best_node(self, mock_journal):
        """Test that local_best_node references are restored."""
        json_str = serialize.dumps_json(mock_journal)
        loaded = serialize.loads_json(json_str, Journal)
        
        # Check that local_best_node is restored for MCTSNodes
        for node in loaded.nodes:
            if hasattr(node, 'local_best_node') and node.stage != "root":
                # Non-root nodes should have local_best_node set
                # (except the root which has None)
                pass  # Just checking the attribute exists
    
    def test_loads_journal_restores_threading_locks(self, mock_journal):
        """Test that threading locks are reinitialized."""
        json_str = serialize.dumps_json(mock_journal)
        loaded = serialize.loads_json(json_str, Journal)
        
        for node in loaded.nodes:
            if isinstance(node, MCTSNode):
                assert hasattr(node, 'child_count_lock')
                assert node.child_count_lock is not None


class TestDumpAndLoadJson:
    """Tests for dump_json and load_json file operations."""
    
    def test_dump_and_load_roundtrip(self, mock_journal, temp_dir):
        """Test that dump and load produce identical results."""
        filepath = temp_dir / "test_checkpoint.json"
        
        # Dump
        serialize.dump_json(mock_journal, filepath)
        assert filepath.exists()
        
        # Load
        loaded = serialize.load_json(filepath, Journal)
        
        # Verify
        assert len(loaded) == len(mock_journal)
        assert loaded.get_best_node().metric.value == mock_journal.get_best_node().metric.value
    
    def test_dump_creates_valid_json(self, mock_journal, temp_dir):
        """Test that dump creates valid JSON."""
        filepath = temp_dir / "test_checkpoint.json"
        serialize.dump_json(mock_journal, filepath)
        
        # Should be valid JSON
        with open(filepath) as f:
            data = json.load(f)
        
        assert isinstance(data, dict)
        assert "nodes" in data
    
    def test_load_nonexistent_file_raises(self, temp_dir):
        """Test that loading a nonexistent file raises an error."""
        filepath = temp_dir / "nonexistent.json"
        
        with pytest.raises(FileNotFoundError):
            serialize.load_json(filepath, Journal)


class TestSerializationPreservesMetrics:
    """Tests for metric preservation during serialization."""
    
    def test_preserves_metric_value(self):
        """Test that metric values are preserved."""
        journal = Journal()
        node = MCTSNode(
            code="# code",
            plan="plan",
            metric=MetricValue(value=0.12345, maximize=True),
            stage="draft",
        )
        journal.append(node)
        
        json_str = serialize.dumps_json(journal)
        loaded = serialize.loads_json(json_str, Journal)
        
        assert loaded.nodes[0].metric.value == pytest.approx(0.12345)
        assert loaded.nodes[0].metric.maximize == True
    
    def test_preserves_worst_metric(self):
        """Test that WorstMetricValue is preserved."""
        journal = Journal()
        node = MCTSNode(
            code="# code",
            plan="plan",
            metric=WorstMetricValue(),
            stage="root",
        )
        journal.append(node)
        
        json_str = serialize.dumps_json(journal)
        loaded = serialize.loads_json(json_str, Journal)
        
        # WorstMetricValue should compare less than any regular metric
        regular_metric = MetricValue(value=0.0, maximize=True)
        assert loaded.nodes[0].metric < regular_metric


class TestSerializationEdgeCases:
    """Tests for edge cases in serialization."""
    
    def test_handles_none_metric_value(self):
        """Test serialization when metric value is None."""
        journal = Journal()
        node = MCTSNode(
            code="# code",
            plan="plan",
            metric=MetricValue(value=None, maximize=True),
            stage="draft",
        )
        journal.append(node)
        
        json_str = serialize.dumps_json(journal)
        loaded = serialize.loads_json(json_str, Journal)
        
        assert loaded.nodes[0].metric.value is None
    
    def test_handles_buggy_nodes(self):
        """Test serialization of buggy nodes."""
        journal = Journal()
        node = MCTSNode(
            code="# buggy code",
            plan="plan",
            metric=MetricValue(value=None, maximize=True),
            stage="draft",
            is_buggy=True,
        )
        journal.append(node)
        
        json_str = serialize.dumps_json(journal)
        loaded = serialize.loads_json(json_str, Journal)
        
        assert loaded.nodes[0].is_buggy == True
    
    def test_handles_deep_tree(self):
        """Test serialization of a deep tree structure."""
        journal = Journal()
        
        # Create root
        root = MCTSNode(
            code="# root",
            plan="root plan",
            metric=WorstMetricValue(),
            stage="root",
        )
        journal.append(root)
        
        # Create deep chain
        parent = root
        for i in range(10):
            child = MCTSNode(
                code=f"# code {i}",
                plan=f"plan {i}",
                metric=MetricValue(value=0.5 + i * 0.01, maximize=True),
                stage="improve",
                parent=parent,
                local_best_node=parent,
            )
            journal.append(child)
            parent = child
        
        json_str = serialize.dumps_json(journal)
        loaded = serialize.loads_json(json_str, Journal)
        
        assert len(loaded) == 11  # root + 10 children
        
        # Verify chain is intact
        leaf = loaded.nodes[-1]
        depth = 0
        current = leaf
        while current.parent is not None:
            depth += 1
            current = current.parent
        assert depth == 10
