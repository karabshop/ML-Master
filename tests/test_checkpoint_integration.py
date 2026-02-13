"""
Integration tests for checkpoint/resume functionality.
"""
import pytest
import tempfile
import shutil
from pathlib import Path

from search.journal import Journal
from search.mcts_node import MCTSNode
from search.node import Node
from utils.metric import MetricValue, WorstMetricValue
from utils import serialize


class TestCheckpointRoundtrip:
    """Integration tests for complete checkpoint/resume cycles."""
    
    @pytest.fixture
    def complex_journal(self):
        """Create a complex journal simulating a real MCTS run."""
        journal = Journal()
        
        # Create virtual root
        root = MCTSNode(
            plan="virtual plan",
            code="# virtual code",
            metric=WorstMetricValue(),
            stage="root",
        )
        root.visits = 100
        root.total_reward = 50.0
        journal.append(root)
        
        # Create multiple draft nodes
        drafts = []
        for i in range(3):
            draft = MCTSNode(
                plan=f"Draft solution {i}: Use model type {i}",
                code=f"# Draft {i}\nimport sklearn\nmodel = Model{i}()",
                metric=MetricValue(value=0.5 + i * 0.05, maximize=True),
                stage="draft",
                parent=root,
                local_best_node=root,
                is_buggy=False if i < 2 else True,
                analysis=f"Analysis for draft {i}",
            )
            draft.visits = 10 + i
            draft.total_reward = 5.0 + i
            journal.append(draft)
            drafts.append(draft)
        
        # Create improvements from the best draft
        best_draft = drafts[1]  # index 1 has metric 0.55
        improvements = []
        for i in range(2):
            improve = MCTSNode(
                plan=f"Improvement {i}: Add feature engineering",
                code=f"# Improve {i}\nimport sklearn\nmodel = ImprovedModel{i}()",
                metric=MetricValue(value=0.6 + i * 0.1, maximize=True),
                stage="improve",
                parent=best_draft,
                local_best_node=best_draft,
                is_buggy=False,
                analysis=f"Analysis for improvement {i}",
            )
            improve.visits = 5
            improve.total_reward = 3.0
            journal.append(improve)
            improvements.append(improve)
        
        # Create a debug branch from the buggy draft
        buggy_draft = drafts[2]
        debug_node = MCTSNode(
            plan="Debug: Fix the bug",
            code="# Fixed code\nmodel = FixedModel()",
            metric=MetricValue(value=0.58, maximize=True),
            stage="debug",
            parent=buggy_draft,
            local_best_node=buggy_draft,
            is_buggy=False,
            is_debug_success=True,
            analysis="Successfully fixed the bug",
        )
        journal.append(debug_node)
        
        return journal
    
    def test_full_checkpoint_roundtrip(self, complex_journal, temp_dir):
        """Test complete save and load cycle preserves all state."""
        checkpoint_path = temp_dir / "checkpoint.json"
        
        # Save
        serialize.dump_json(complex_journal, checkpoint_path)
        
        # Load
        loaded = serialize.load_json(checkpoint_path, Journal)
        
        # Verify node count
        assert len(loaded) == len(complex_journal)
        
        # Verify all nodes are MCTSNode
        for node in loaded.nodes:
            assert isinstance(node, MCTSNode)
        
        # Verify best node
        original_best = complex_journal.get_best_node()
        loaded_best = loaded.get_best_node()
        assert original_best.metric.value == loaded_best.metric.value
        assert original_best.id == loaded_best.id
    
    def test_preserves_tree_structure(self, complex_journal, temp_dir):
        """Test that tree structure is fully preserved."""
        checkpoint_path = temp_dir / "checkpoint.json"
        
        serialize.dump_json(complex_journal, checkpoint_path)
        loaded = serialize.load_json(checkpoint_path, Journal)
        
        # Build original structure map
        original_structure = {}
        for node in complex_journal.nodes:
            parent_id = node.parent.id if node.parent else None
            children_ids = {c.id for c in node.children}
            original_structure[node.id] = {
                "parent": parent_id,
                "children": children_ids,
            }
        
        # Verify loaded structure matches
        for node in loaded.nodes:
            parent_id = node.parent.id if node.parent else None
            children_ids = {c.id for c in node.children}
            
            assert parent_id == original_structure[node.id]["parent"]
            assert children_ids == original_structure[node.id]["children"]
    
    def test_preserves_mcts_attributes(self, complex_journal, temp_dir):
        """Test that MCTS-specific attributes are preserved."""
        checkpoint_path = temp_dir / "checkpoint.json"
        
        serialize.dump_json(complex_journal, checkpoint_path)
        loaded = serialize.load_json(checkpoint_path, Journal)
        
        id_to_original = {n.id: n for n in complex_journal.nodes}
        
        for loaded_node in loaded.nodes:
            original = id_to_original[loaded_node.id]
            
            # Check MCTS-specific attributes
            assert loaded_node.visits == original.visits
            assert loaded_node.total_reward == pytest.approx(original.total_reward)
            assert loaded_node.stage == original.stage
            assert loaded_node.is_terminal == original.is_terminal
    
    def test_preserves_node_content(self, complex_journal, temp_dir):
        """Test that node content (code, plan, analysis) is preserved."""
        checkpoint_path = temp_dir / "checkpoint.json"
        
        serialize.dump_json(complex_journal, checkpoint_path)
        loaded = serialize.load_json(checkpoint_path, Journal)
        
        id_to_original = {n.id: n for n in complex_journal.nodes}
        
        for loaded_node in loaded.nodes:
            original = id_to_original[loaded_node.id]
            
            assert loaded_node.code == original.code
            assert loaded_node.plan == original.plan
            if original.analysis is not None:
                assert loaded_node.analysis == original.analysis
    
    def test_resume_can_find_leaf_nodes(self, complex_journal, temp_dir):
        """Test that after loading, we can find leaf nodes to continue from."""
        checkpoint_path = temp_dir / "checkpoint.json"
        
        serialize.dump_json(complex_journal, checkpoint_path)
        loaded = serialize.load_json(checkpoint_path, Journal)
        
        # Find leaf nodes (nodes without children that aren't buggy)
        leaf_nodes = [
            n for n in loaded.nodes 
            if n.is_leaf and not n.is_buggy and n.stage != "root"
        ]
        
        assert len(leaf_nodes) > 0
        
        # Verify these are expandable
        for leaf in leaf_nodes:
            # Should have a parent
            assert leaf.parent is not None
            # Should be in journal
            assert leaf in loaded.nodes


class TestCheckpointEdgeCases:
    """Test edge cases in checkpoint/resume."""
    
    def test_empty_journal_roundtrip(self, temp_dir):
        """Test saving and loading an empty journal."""
        journal = Journal()
        checkpoint_path = temp_dir / "empty_checkpoint.json"
        
        serialize.dump_json(journal, checkpoint_path)
        loaded = serialize.load_json(checkpoint_path, Journal)
        
        assert len(loaded) == 0
    
    def test_single_node_roundtrip(self, temp_dir):
        """Test saving and loading a journal with single node."""
        journal = Journal()
        node = MCTSNode(
            code="# code",
            plan="plan",
            metric=MetricValue(value=0.5, maximize=True),
            stage="draft",
        )
        journal.append(node)
        
        checkpoint_path = temp_dir / "single_checkpoint.json"
        
        serialize.dump_json(journal, checkpoint_path)
        loaded = serialize.load_json(checkpoint_path, Journal)
        
        assert len(loaded) == 1
        assert loaded.nodes[0].id == node.id
    
    def test_very_deep_tree(self, temp_dir):
        """Test checkpoint with a very deep tree."""
        journal = Journal()
        
        root = MCTSNode(
            code="# root",
            plan="root",
            metric=WorstMetricValue(),
            stage="root",
        )
        journal.append(root)
        
        # Create a chain of 50 nodes
        parent = root
        for i in range(50):
            child = MCTSNode(
                code=f"# node {i}",
                plan=f"plan {i}",
                metric=MetricValue(value=0.5 + i * 0.005, maximize=True),
                stage="improve",
                parent=parent,
                local_best_node=parent,
            )
            journal.append(child)
            parent = child
        
        checkpoint_path = temp_dir / "deep_checkpoint.json"
        
        serialize.dump_json(journal, checkpoint_path)
        loaded = serialize.load_json(checkpoint_path, Journal)
        
        assert len(loaded) == 51
        
        # Verify chain integrity
        leaf = loaded.nodes[-1]
        depth = 0
        current = leaf
        while current.parent is not None:
            depth += 1
            current = current.parent
        assert depth == 50
    
    def test_wide_tree(self, temp_dir):
        """Test checkpoint with a very wide tree (many children per node)."""
        journal = Journal()
        
        root = MCTSNode(
            code="# root",
            plan="root",
            metric=WorstMetricValue(),
            stage="root",
        )
        journal.append(root)
        
        # Create 50 children of root
        for i in range(50):
            child = MCTSNode(
                code=f"# draft {i}",
                plan=f"plan {i}",
                metric=MetricValue(value=0.5 + i * 0.001, maximize=True),
                stage="draft",
                parent=root,
                local_best_node=root,
            )
            journal.append(child)
        
        checkpoint_path = temp_dir / "wide_checkpoint.json"
        
        serialize.dump_json(journal, checkpoint_path)
        loaded = serialize.load_json(checkpoint_path, Journal)
        
        assert len(loaded) == 51
        assert loaded.nodes[0].num_children == 50
    
    def test_special_characters_in_code(self, temp_dir):
        """Test checkpoint with special characters in code."""
        journal = Journal()
        
        code_with_special = '''
# Special chars: "quotes", 'apostrophes', \\backslash
s = "unicode: 日本語, émojis: 🎉"
regex = r"\\d+\\.\\d+"
'''
        
        node = MCTSNode(
            code=code_with_special,
            plan="Handle special characters",
            metric=MetricValue(value=0.5, maximize=True),
            stage="draft",
        )
        journal.append(node)
        
        checkpoint_path = temp_dir / "special_checkpoint.json"
        
        serialize.dump_json(journal, checkpoint_path)
        loaded = serialize.load_json(checkpoint_path, Journal)
        
        assert loaded.nodes[0].code == code_with_special


class TestCheckpointRecovery:
    """Test recovery scenarios for checkpoints."""
    
    def test_load_corrupted_checkpoint_fails_gracefully(self, temp_dir):
        """Test that loading corrupted checkpoint raises appropriate error."""
        checkpoint_path = temp_dir / "corrupted.json"
        
        # Write invalid JSON
        with open(checkpoint_path, "w") as f:
            f.write("{invalid json content")
        
        with pytest.raises(Exception):  # Could be JSONDecodeError or similar
            serialize.load_json(checkpoint_path, Journal)
    
    def test_load_empty_file_fails_gracefully(self, temp_dir):
        """Test that loading empty file raises appropriate error."""
        checkpoint_path = temp_dir / "empty.json"
        
        # Write empty file
        with open(checkpoint_path, "w") as f:
            pass
        
        with pytest.raises(Exception):
            serialize.load_json(checkpoint_path, Journal)
