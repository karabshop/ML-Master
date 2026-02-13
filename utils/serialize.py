import copy
import json
from pathlib import Path
from typing import Type, TypeVar
import logging

import dataclasses_json
from search.journal import Journal
from search.node import Node

logger = logging.getLogger("ml-master")


def dumps_json(obj: dataclasses_json.DataClassJsonMixin):
    """Serialize AIDE dataclasses (such as Journals) to JSON.
    
    Handles special cases for Journal objects:
    - Converts parent/child relationships to ID mappings
    - Removes non-serializable fields (locks, circular references)
    - Preserves MCTSNode-specific fields
    - Stores node type information for proper deserialization
    """
    if isinstance(obj, Journal):
        obj = copy.deepcopy(obj)
        node2parent = {n.id: n.parent.id for n in obj.nodes if n.parent is not None}
        
        # Store node types for proper deserialization
        node2type = {n.id: type(n).__name__ for n in obj.nodes}
        
        # Handle local_best_node - check for attribute existence (MCTSNode specific)
        node2best_local_node = {}
        for n in obj.nodes:
            if hasattr(n, 'local_best_node') and n.local_best_node is not None:
                if n.local_best_node.metric is not None and n.local_best_node.metric.value is not None:
                    node2best_local_node[n.id] = n.local_best_node.id
        
        # Clear non-serializable fields
        for n in obj.nodes:
            n.parent = None
            if hasattr(n, 'local_best_node'):
                n.local_best_node = None
            if hasattr(n, 'child_count_lock'):
                n.child_count_lock = None
            n.children = set()

    obj_dict = obj.to_dict()

    if isinstance(obj, Journal):
        obj_dict["node2parent"] = node2parent  # type: ignore
        obj_dict["node2best_local_node"] = node2best_local_node
        obj_dict["node2type"] = node2type
        obj_dict["__version"] = "3"  # Bump version for checkpoint support

    return json.dumps(obj_dict, separators=(",", ":"))


def dump_json(obj: dataclasses_json.DataClassJsonMixin, path: Path):
    with open(path, "w") as f:
        f.write(dumps_json(obj))


G = TypeVar("G", bound=dataclasses_json.DataClassJsonMixin)


def loads_json(s: str, cls: Type[G]) -> G:
    """Deserialize JSON to AIDE dataclasses.
    
    Handles special cases for Journal objects:
    - Reconstructs nodes with proper types (Node vs MCTSNode)
    - Reconstructs parent/child relationships from ID mappings
    - Restores local_best_node references for MCTSNode
    - Reinitializes threading locks
    """
    obj_dict = json.loads(s)
    
    if cls == Journal:
        # Handle Journal specially to reconstruct proper node types
        from search.mcts_node import MCTSNode
        
        node2type = obj_dict.get("node2type", {})
        raw_nodes = obj_dict.get("nodes", [])
        
        # Reconstruct nodes with proper types
        reconstructed_nodes = []
        for node_dict in raw_nodes:
            node_id = node_dict.get("id")
            node_type_name = node2type.get(node_id, "Node")
            
            # Create node with proper type
            if node_type_name == "MCTSNode":
                node = MCTSNode.from_dict(node_dict)
            else:
                node = Node.from_dict(node_dict)
            
            reconstructed_nodes.append(node)
        
        # Create journal with reconstructed nodes
        obj = Journal(nodes=reconstructed_nodes)
        id2nodes = {n.id: n for n in obj.nodes}
        
        # Restore parent-child relationships
        for child_id, parent_id in obj_dict.get("node2parent", {}).items():
            if child_id in id2nodes and parent_id in id2nodes:
                id2nodes[child_id].parent = id2nodes[parent_id]
                id2nodes[child_id].__post_init__()
        
        # Restore local_best_node references (MCTSNode specific)
        for node_id, best_node_id in obj_dict.get("node2best_local_node", {}).items():
            if node_id in id2nodes and best_node_id in id2nodes:
                node = id2nodes[node_id]
                if hasattr(node, 'local_best_node'):
                    node.local_best_node = id2nodes[best_node_id]
        
        # Reinitialize threading locks for MCTSNodes
        import threading
        for n in obj.nodes:
            if hasattr(n, 'child_count_lock'):
                n.child_count_lock = threading.Lock()
                
        logger.info(f"Loaded journal with {len(obj.nodes)} nodes")
        return obj
    else:
        # Default deserialization for other types
        return cls.from_dict(obj_dict)


def load_json(path: Path, cls: Type[G]) -> G:
    with open(path, "r") as f:
        return loads_json(f.read(), cls)