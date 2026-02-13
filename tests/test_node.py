"""
Tests for search/node.py and search/mcts_node.py - Node classes.
"""
import pytest
import threading
from search.node import Node
from search.mcts_node import MCTSNode
from utils.metric import MetricValue, WorstMetricValue


class TestNode:
    """Tests for the base Node class."""
    
    def test_create_node(self, sample_code, sample_plan):
        """Test basic node creation."""
        node = Node(code=sample_code, plan=sample_plan)
        
        assert node.code == sample_code
        assert node.plan == sample_plan
        assert node.id is not None
        assert len(node.id) > 0
    
    def test_node_id_unique(self, sample_code, sample_plan):
        """Test that each node gets a unique ID."""
        node1 = Node(code=sample_code, plan=sample_plan)
        node2 = Node(code=sample_code, plan=sample_plan)
        
        assert node1.id != node2.id
    
    def test_node_parent_child_relationship(self, sample_code, sample_plan):
        """Test parent-child relationships are established."""
        parent = Node(code=sample_code, plan="parent plan")
        child = Node(code=sample_code, plan="child plan", parent=parent)
        
        assert child.parent == parent
        assert child in parent.children
    
    def test_node_is_leaf(self, sample_code, sample_plan):
        """Test is_leaf property."""
        parent = Node(code=sample_code, plan="parent plan")
        child = Node(code=sample_code, plan="child plan", parent=parent)
        
        assert child.is_leaf == True
        assert parent.is_leaf == False
    
    def test_node_stage_name_draft(self, sample_code, sample_plan):
        """Test stage_name is 'draft' for root nodes."""
        node = Node(code=sample_code, plan=sample_plan)
        
        assert node.stage_name == "draft"
    
    def test_node_stage_name_debug(self, sample_code, sample_plan):
        """Test stage_name is 'debug' when parent is buggy."""
        parent = Node(code=sample_code, plan="buggy parent", is_buggy=True)
        child = Node(code=sample_code, plan="fix attempt", parent=parent)
        
        assert child.stage_name == "debug"
    
    def test_node_stage_name_improve(self, sample_code, sample_plan):
        """Test stage_name is 'improve' when parent is not buggy."""
        parent = Node(code=sample_code, plan="good parent", is_buggy=False)
        child = Node(code=sample_code, plan="improvement", parent=parent)
        
        assert child.stage_name == "improve"
    
    def test_node_equality(self, sample_code, sample_plan):
        """Test node equality is based on ID."""
        node1 = Node(code=sample_code, plan=sample_plan)
        node2 = Node(code=sample_code, plan=sample_plan)
        
        assert node1 != node2  # Different IDs
        
        # Same node should be equal to itself
        assert node1 == node1
    
    def test_node_hash(self, sample_code, sample_plan):
        """Test node hashing works."""
        node = Node(code=sample_code, plan=sample_plan)
        
        # Should be hashable
        node_set = {node}
        assert node in node_set
    
    def test_debug_depth_non_debug(self, sample_code, sample_plan):
        """Test debug_depth is 0 for non-debug nodes."""
        node = Node(code=sample_code, plan=sample_plan)
        
        assert node.debug_depth == 0
    
    def test_debug_depth_single(self, sample_code, sample_plan):
        """Test debug_depth is 1 for first debug attempt."""
        buggy_parent = Node(code=sample_code, plan="buggy", is_buggy=True)
        debug_child = Node(code=sample_code, plan="fix", parent=buggy_parent)
        
        assert debug_child.debug_depth == 1
    
    def test_debug_depth_chain(self, sample_code, sample_plan):
        """Test debug_depth increases with consecutive debug attempts."""
        buggy1 = Node(code=sample_code, plan="buggy1", is_buggy=True)
        buggy2 = Node(code=sample_code, plan="buggy2", is_buggy=True, parent=buggy1)
        buggy3 = Node(code=sample_code, plan="buggy3", is_buggy=True, parent=buggy2)
        
        assert buggy1.debug_depth == 0  # Root, no parent
        assert buggy2.debug_depth == 1
        assert buggy3.debug_depth == 2


class TestMCTSNode:
    """Tests for the MCTSNode class."""
    
    def test_create_mcts_node(self, sample_code, sample_plan):
        """Test basic MCTSNode creation."""
        node = MCTSNode(
            code=sample_code,
            plan=sample_plan,
            stage="draft",
        )
        
        assert node.code == sample_code
        assert node.stage == "draft"
        assert node.visits == 0
        assert node.total_reward == 0.0
    
    def test_mcts_node_invalid_stage(self, sample_code, sample_plan):
        """Test that invalid stage raises error."""
        with pytest.raises(ValueError):
            MCTSNode(
                code=sample_code,
                plan=sample_plan,
                stage="invalid_stage",
            )
    
    def test_mcts_node_valid_stages(self, sample_code, sample_plan):
        """Test all valid stages can be created."""
        for stage in ["root", "improve", "debug", "draft"]:
            node = MCTSNode(
                code=sample_code,
                plan=sample_plan,
                stage=stage,
            )
            assert node.stage == stage
    
    def test_uct_value_unvisited(self, sample_code, sample_plan):
        """Test UCT value is infinite for unvisited nodes."""
        parent = MCTSNode(
            code=sample_code,
            plan="parent",
            stage="root",
        )
        parent.visits = 10
        
        child = MCTSNode(
            code=sample_code,
            plan="child",
            stage="draft",
            parent=parent,
        )
        
        assert child.uct_value() == float('inf')
    
    def test_uct_value_visited(self, sample_code, sample_plan):
        """Test UCT value calculation for visited nodes."""
        parent = MCTSNode(
            code=sample_code,
            plan="parent",
            stage="root",
        )
        parent.visits = 100
        
        child = MCTSNode(
            code=sample_code,
            plan="child",
            stage="draft",
            parent=parent,
        )
        child.visits = 10
        child.total_reward = 5.0
        
        uct = child.uct_value()
        
        # UCT should be finite and reasonable
        assert uct != float('inf')
        assert uct > 0
    
    def test_update_method(self, sample_code, sample_plan):
        """Test the update method updates visits and reward."""
        node = MCTSNode(
            code=sample_code,
            plan=sample_plan,
            stage="draft",
        )
        
        node.update(0.5)
        
        assert node.visits == 1
        assert node.total_reward == 0.5
        
        node.update(0.3)
        
        assert node.visits == 2
        assert node.total_reward == pytest.approx(0.8)
    
    def test_num_children(self, sample_code, sample_plan):
        """Test num_children property."""
        parent = MCTSNode(
            code=sample_code,
            plan="parent",
            stage="root",
        )
        
        assert parent.num_children == 0
        
        MCTSNode(code=sample_code, plan="child1", stage="draft", parent=parent)
        MCTSNode(code=sample_code, plan="child2", stage="draft", parent=parent)
        
        assert parent.num_children == 2
    
    def test_has_no_bug_child_false(self, sample_code, sample_plan):
        """Test has_no_bug_child when all children are buggy."""
        parent = MCTSNode(
            code=sample_code,
            plan="parent",
            stage="root",
        )
        
        MCTSNode(code=sample_code, plan="buggy1", stage="debug", parent=parent, is_buggy=True)
        MCTSNode(code=sample_code, plan="buggy2", stage="debug", parent=parent, is_buggy=True)
        
        assert parent.has_no_bug_child() == False
    
    def test_has_no_bug_child_true(self, sample_code, sample_plan):
        """Test has_no_bug_child when at least one child is not buggy."""
        parent = MCTSNode(
            code=sample_code,
            plan="parent",
            stage="root",
        )
        
        MCTSNode(code=sample_code, plan="buggy", stage="debug", parent=parent, is_buggy=True)
        MCTSNode(code=sample_code, plan="good", stage="improve", parent=parent, is_buggy=False)
        
        assert parent.has_no_bug_child() == True
    
    def test_child_count_lock(self, sample_code, sample_plan):
        """Test that child_count_lock is a threading.Lock."""
        node = MCTSNode(
            code=sample_code,
            plan=sample_plan,
            stage="draft",
        )
        
        assert isinstance(node.child_count_lock, type(threading.Lock()))
    
    def test_add_expected_child_count(self, sample_code, sample_plan):
        """Test incrementing expected child count."""
        node = MCTSNode(
            code=sample_code,
            plan=sample_plan,
            stage="draft",
        )
        
        assert node.expected_child_count == 0
        
        node.add_expected_child_count()
        
        assert node.expected_child_count == 1
    
    def test_sub_expected_child_count(self, sample_code, sample_plan):
        """Test decrementing expected child count."""
        node = MCTSNode(
            code=sample_code,
            plan=sample_plan,
            stage="draft",
        )
        node.expected_child_count = 2
        
        node.sub_expected_child_count()
        
        assert node.expected_child_count == 1
    
    def test_getstate_removes_lock(self, sample_code, sample_plan):
        """Test __getstate__ removes the threading lock."""
        node = MCTSNode(
            code=sample_code,
            plan=sample_plan,
            stage="draft",
        )
        
        state = node.__getstate__()
        
        assert 'child_count_lock' not in state
    
    def test_setstate_restores_lock(self, sample_code, sample_plan):
        """Test __setstate__ creates a new threading lock."""
        node = MCTSNode(
            code=sample_code,
            plan=sample_plan,
            stage="draft",
        )
        
        state = node.__getstate__()
        
        # Create a new node and restore state
        new_node = MCTSNode(
            code="temp",
            plan="temp",
            stage="draft",
        )
        new_node.__setstate__(state)
        
        assert isinstance(new_node.child_count_lock, type(threading.Lock()))


class TestMCTSNodeMemory:
    """Tests for MCTSNode memory-related methods."""
    
    def test_fetch_child_memory_no_children(self, sample_code, sample_plan):
        """Test fetch_child_memory with no children."""
        node = MCTSNode(
            code=sample_code,
            plan=sample_plan,
            stage="root",
        )
        
        memory = node.fetch_child_memory()
        
        assert "no previous memory" in memory.lower()
    
    def test_fetch_child_memory_with_children(self, sample_code, sample_plan):
        """Test fetch_child_memory includes child info."""
        parent = MCTSNode(
            code=sample_code,
            plan="parent",
            stage="root",
        )
        
        child = MCTSNode(
            code=sample_code,
            plan="child plan",
            stage="draft",
            parent=parent,
            is_buggy=False,
            metric=MetricValue(value=0.85, maximize=True),
            analysis="Good results",
        )
        
        memory = parent.fetch_child_memory()
        
        assert "child plan" in memory
        assert "0.85" in memory
    
    def test_fetch_child_memory_buggy_child(self, sample_code, sample_plan):
        """Test fetch_child_memory with buggy children."""
        parent = MCTSNode(
            code=sample_code,
            plan="parent",
            stage="root",
        )
        
        MCTSNode(
            code=sample_code,
            plan="buggy plan",
            stage="draft",
            parent=parent,
            is_buggy=True,
        )
        
        memory = parent.fetch_child_memory()
        
        assert "bugs" in memory.lower()
