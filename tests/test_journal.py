"""
Tests for search/journal.py - Journal functionality.
"""
import pytest
from search.journal import (
    Journal,
    get_path_to_node,
    get_longest_path,
    filter_on_path,
    filter_for_best_path,
    filter_journal,
)
from search.node import Node
from search.mcts_node import MCTSNode
from utils.metric import MetricValue, WorstMetricValue


class TestJournal:
    """Tests for the Journal class."""
    
    def test_create_empty_journal(self):
        """Test creating an empty journal."""
        journal = Journal()
        
        assert len(journal) == 0
        assert journal.nodes == []
    
    def test_append_node(self, mock_node):
        """Test appending a node to the journal."""
        journal = Journal()
        journal.append(mock_node)
        
        assert len(journal) == 1
        assert journal.nodes[0] == mock_node
        assert mock_node.step == 0
    
    def test_append_sets_step(self, sample_code, sample_plan, mock_metric_value):
        """Test that append sets the step correctly."""
        journal = Journal()
        
        for i in range(5):
            node = Node(code=sample_code, plan=sample_plan, metric=mock_metric_value)
            journal.append(node)
            assert node.step == i
    
    def test_getitem(self, mock_journal):
        """Test indexing into the journal."""
        first_node = mock_journal[0]
        second_node = mock_journal[1]
        
        assert first_node.step == 0
        assert second_node.step == 1
    
    def test_len(self, mock_journal):
        """Test len() on journal."""
        assert len(mock_journal) == 3
    
    def test_draft_nodes(self, sample_code, sample_plan, mock_metric_value):
        """Test draft_nodes property."""
        journal = Journal()
        
        # Add nodes without parents (drafts)
        draft1 = Node(code=sample_code, plan="draft1", metric=mock_metric_value)
        draft2 = Node(code=sample_code, plan="draft2", metric=mock_metric_value)
        
        journal.append(draft1)
        journal.append(draft2)
        
        # Add a child node
        child = Node(code=sample_code, plan="child", metric=mock_metric_value, parent=draft1)
        journal.append(child)
        
        drafts = journal.draft_nodes
        
        assert len(drafts) == 2
        assert draft1 in drafts
        assert draft2 in drafts
        assert child not in drafts
    
    def test_buggy_nodes(self, sample_code, sample_plan, mock_metric_value):
        """Test buggy_nodes property."""
        journal = Journal()
        
        good_node = Node(code=sample_code, plan="good", metric=mock_metric_value, is_buggy=False)
        buggy_node = Node(code=sample_code, plan="buggy", metric=mock_metric_value, is_buggy=True)
        
        journal.append(good_node)
        journal.append(buggy_node)
        
        buggy = journal.buggy_nodes
        
        assert len(buggy) == 1
        assert buggy_node in buggy
        assert good_node not in buggy
    
    def test_good_nodes(self, sample_code, sample_plan, mock_metric_value):
        """Test good_nodes property."""
        journal = Journal()
        
        good_node = Node(code=sample_code, plan="good", metric=mock_metric_value, is_buggy=False)
        buggy_node = Node(code=sample_code, plan="buggy", metric=mock_metric_value, is_buggy=True)
        
        journal.append(good_node)
        journal.append(buggy_node)
        
        good = journal.good_nodes
        
        assert len(good) == 1
        assert good_node in good
        assert buggy_node not in good
    
    def test_get_best_node(self, sample_code, sample_plan):
        """Test get_best_node returns node with best metric."""
        journal = Journal()
        
        node1 = Node(
            code=sample_code,
            plan="low",
            metric=MetricValue(value=0.5, maximize=True),
            is_buggy=False,
        )
        node2 = Node(
            code=sample_code,
            plan="high",
            metric=MetricValue(value=0.9, maximize=True),
            is_buggy=False,
        )
        node3 = Node(
            code=sample_code,
            plan="medium",
            metric=MetricValue(value=0.7, maximize=True),
            is_buggy=False,
        )
        
        journal.append(node1)
        journal.append(node2)
        journal.append(node3)
        
        best = journal.get_best_node()
        
        assert best == node2
        assert best.metric.value == 0.9
    
    def test_get_best_node_excludes_buggy(self, sample_code, sample_plan):
        """Test get_best_node excludes buggy nodes by default."""
        journal = Journal()
        
        good_node = Node(
            code=sample_code,
            plan="good",
            metric=MetricValue(value=0.7, maximize=True),
            is_buggy=False,
        )
        buggy_node = Node(
            code=sample_code,
            plan="buggy",
            metric=MetricValue(value=0.95, maximize=True),
            is_buggy=True,
        )
        
        journal.append(good_node)
        journal.append(buggy_node)
        
        best = journal.get_best_node(only_good=True)
        
        assert best == good_node
    
    def test_get_best_node_include_buggy(self, sample_code, sample_plan):
        """Test get_best_node can include buggy nodes."""
        journal = Journal()
        
        good_node = Node(
            code=sample_code,
            plan="good",
            metric=MetricValue(value=0.7, maximize=True),
            is_buggy=False,
        )
        buggy_node = Node(
            code=sample_code,
            plan="buggy",
            metric=MetricValue(value=0.95, maximize=True),
            is_buggy=True,
        )
        
        journal.append(good_node)
        journal.append(buggy_node)
        
        best = journal.get_best_node(only_good=False)
        
        assert best == buggy_node
    
    def test_get_best_node_empty_journal(self):
        """Test get_best_node on empty journal."""
        journal = Journal()
        
        best = journal.get_best_node()
        
        assert best is None
    
    def test_get_best_node_no_good_nodes(self, sample_code, sample_plan):
        """Test get_best_node when all nodes are buggy."""
        journal = Journal()
        
        buggy_node = Node(
            code=sample_code,
            plan="buggy",
            metric=MetricValue(value=0.95, maximize=True),
            is_buggy=True,
        )
        journal.append(buggy_node)
        
        best = journal.get_best_node(only_good=True)
        
        assert best is None
    
    def test_get_metric_history(self, sample_code, sample_plan):
        """Test get_metric_history returns all metrics."""
        journal = Journal()
        
        for i in range(3):
            node = Node(
                code=sample_code,
                plan=f"plan {i}",
                metric=MetricValue(value=0.5 + i * 0.1, maximize=True),
            )
            journal.append(node)
        
        history = journal.get_metric_history()
        
        assert len(history) == 3
        assert history[0].value == pytest.approx(0.5)
        assert history[1].value == pytest.approx(0.6)
        assert history[2].value == pytest.approx(0.7)


class TestJournalSummary:
    """Tests for Journal summary generation."""
    
    def test_generate_summary(self, sample_code, sample_plan):
        """Test basic summary generation."""
        journal = Journal()
        
        node = Node(
            code=sample_code,
            plan="test plan",
            metric=MetricValue(value=0.85, maximize=True),
            is_buggy=False,
            analysis="Analysis text here",
        )
        journal.append(node)
        
        summary = journal.generate_summary()
        
        assert "test plan" in summary
        assert "0.85" in summary
        assert "Analysis text here" in summary
    
    def test_generate_summary_excludes_buggy(self, sample_code, sample_plan):
        """Test summary excludes buggy nodes."""
        journal = Journal()
        
        good_node = Node(
            code=sample_code,
            plan="good plan",
            metric=MetricValue(value=0.85, maximize=True),
            is_buggy=False,
            analysis="Good analysis",
        )
        buggy_node = Node(
            code=sample_code,
            plan="buggy plan",
            metric=MetricValue(value=0.90, maximize=True),
            is_buggy=True,
            analysis="Buggy analysis",
        )
        
        journal.append(good_node)
        journal.append(buggy_node)
        
        summary = journal.generate_summary()
        
        assert "good plan" in summary
        assert "buggy plan" not in summary


class TestPathFunctions:
    """Tests for path-related functions."""
    
    def test_get_path_to_node_root(self, mock_journal):
        """Test path to root node."""
        root_id = mock_journal.nodes[0].id
        
        path = get_path_to_node(mock_journal, root_id)
        
        assert len(path) == 1
        assert path[0] == root_id
    
    def test_get_path_to_node_child(self, mock_journal):
        """Test path from root to child."""
        root_id = mock_journal.nodes[0].id
        child_id = mock_journal.nodes[1].id
        
        path = get_path_to_node(mock_journal, child_id)
        
        assert len(path) == 2
        assert path[0] == root_id
        assert path[1] == child_id
    
    def test_get_path_to_node_grandchild(self, mock_journal):
        """Test path from root to grandchild."""
        root_id = mock_journal.nodes[0].id
        child_id = mock_journal.nodes[1].id
        grandchild_id = mock_journal.nodes[2].id
        
        path = get_path_to_node(mock_journal, grandchild_id)
        
        assert len(path) == 3
        assert path[0] == root_id
        assert path[1] == child_id
        assert path[2] == grandchild_id
    
    def test_get_longest_path(self, mock_journal):
        """Test finding the longest path."""
        longest_path = get_longest_path(mock_journal)
        
        assert len(longest_path) == 3  # root -> draft -> improved
    
    def test_filter_on_path(self, mock_journal):
        """Test filtering journal to specific path."""
        root_id = mock_journal.nodes[0].id
        child_id = mock_journal.nodes[1].id
        
        path = [root_id, child_id]
        filtered = filter_on_path(mock_journal, path)
        
        assert len(filtered) == 2
        filtered_ids = [n.id for n in filtered.nodes]
        assert root_id in filtered_ids
        assert child_id in filtered_ids
    
    def test_filter_for_best_path(self, mock_journal):
        """Test filtering for path to best node."""
        best_node = mock_journal.get_best_node()
        
        filtered = filter_for_best_path(mock_journal, best_node.id)
        
        # Should include path from root to best
        assert len(filtered) >= 1
        assert filtered.nodes[-1].id == best_node.id
    
    def test_filter_journal(self, mock_journal):
        """Test the main filter_journal function."""
        filtered = filter_journal(mock_journal)
        
        # Should return a valid filtered journal
        assert len(filtered) >= 1
        assert isinstance(filtered, Journal)
