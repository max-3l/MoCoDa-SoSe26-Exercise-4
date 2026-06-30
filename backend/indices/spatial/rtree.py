from dataclasses import dataclass, field
import math
from typing import Iterable, List, Optional, Union

from backend.data.models import IndexableSpatialObject, BoundingBox, NDPoint

import heapq

@dataclass
class Node:
    """Represents an internal or leaf node in the R-tree."""
    children: List[Union["Node", IndexableSpatialObject]] = field(default_factory=list)
    parent: Optional["Node"] = None

    mbr: Optional[BoundingBox] = None

    def update_mbr(self) -> None:
        """
        Recompute this node's MBR from its children and propagate upwards.
        This ensures that parent nodes always have MBRs that encompass all
        their descendants.
        """
        if not self.children:
            self.mbr = None
        else:
            if self.is_leaf():
                self.mbr = self.children[0].mbr
                for child in self.children[1:]:
                    if not isinstance(child, Node):
                        self.mbr = self.mbr.enlarge_with(child)
            else:
                node_children = [child for child in self.children if isinstance(child, Node) and child.mbr is not None]
                if not node_children:
                    self.mbr = None
                else:
                    self.mbr = node_children[0].mbr
                    for child in node_children[1:]:
                        self.mbr = self.mbr.enlarge_with(child.mbr)

        # propagate updated MBR to parent
        if self.parent is not None:
            self.parent.update_mbr()

    def is_leaf(self) -> bool:
        """Check if this node is a leaf (contains Points rather than Nodes)."""
        return len(self.children) == 0 or not isinstance(self.children[0], Node)

    def all_points(self) -> Iterable[IndexableSpatialObject]:
        """Recursively yield all points stored in this subtree."""
        for child in self.children:
            if isinstance(child, Node):
                yield from child.all_points()
            else:
                yield child

class RTree:
    """
    R-tree spatial index for n-dimensional spatial objects.
    
    The R-tree organizes points hierarchically using bounding rectangles,
    enabling efficient spatial queries.
    """

    def __init__(self, node_capacity: int) -> None:
        """
        Initialize an empty R-tree.
        
        Args:
            node_capacity: Maximum number of children per node before splitting.
        """
        self.root: Node = Node(children=[], parent=None)
        self.node_capacity: int = node_capacity

    def all_items(self) -> List[IndexableSpatialObject]:
        """Return a list of all spatial objects stored in the R-tree."""
        return list(self.root.all_points())

    def bulk_load(self, points: List[IndexableSpatialObject]) -> None:
        """
        Bulk load points into the R-tree using a the Sort Tile Recursive (STR) algorithm.
        """
        if not points:
            self.root = Node(children=[], parent=None)
            return

        def recursive_build(elements: List[IndexableSpatialObject]) -> List[Node]:
            x_center = lambda p: p.mbr.min_coordinates[0] + (p.mbr.max_coordinates[0] - p.mbr.min_coordinates[0]) / 2
            elements.sort(key=x_center)
            number_of_leafs = math.ceil(len(elements) / self.node_capacity)
            num_slices = math.ceil(number_of_leafs ** 0.5)
            total = len(elements)
            base, rem = divmod(total, num_slices)
            slices = []
            start = 0
            for i in range(num_slices):
                size = base + (1 if i < rem else 0)
                slices.append(elements[start:start + size])
                start += size

            leaf_nodes = []
            for sl in slices:
                y_center = lambda p: p.mbr.min_coordinates[1] + (p.mbr.max_coordinates[1] - p.mbr.min_coordinates[1]) / 2
                sl.sort(key=y_center)
                for i in range(0, len(sl), self.node_capacity):
                    leaf = Node(children=sl[i:i + self.node_capacity], parent=None)
                    leaf.update_mbr()
                    leaf_nodes.append(leaf)
            return leaf_nodes

        current_nodes = points
        while len(current_nodes) != 1:
            current_nodes = recursive_build(current_nodes)
        self.root = current_nodes[0]

    def _choose_leaf(self, point: IndexableSpatialObject) -> Node:
        """
        Find the best leaf node to insert a point.
        
        Traverses the tree, choosing at each level the child whose MBR
        needs the least enlargement to accommodate the point.
        """
        current_node = self.root
        while True:
            # if current node is a leaf, return it
            if current_node.is_leaf() or len(current_node.children) == 0:
                return current_node

            # prefer child whose mbr already includes the point
            chosen = None
            best_increase = float('inf')

            for node in current_node.children:
                # node here should be a Node (internal child)
                node_mbr = node.mbr if isinstance(node, Node) else None
                if node_mbr and node_mbr.intersects(point.mbr):
                    chosen = node
                    best_increase = 0.0
                else:
                    increase = node_mbr.enlarged_area_with(point) if node_mbr else float('inf')
                    if increase < best_increase:
                        chosen = node
                        best_increase = increase
                    elif increase == best_increase:
                        if node_mbr and chosen and node_mbr.area() < chosen.mbr.area():
                            chosen = node

            assert chosen is not None, "Should always find a child node"
            current_node = chosen

    def _split_node(self, node: Node) -> Node:
        """
        Split an overfull node into two nodes.
        
        Uses a simple linear split: divides children into two halves by their MBRs minimum x coordinate.
        Returns the newly created sibling node.
        """
        orig = list(node.children)
        orig.sort(
            key=lambda child: (
                child.mbr.min_coordinates[0]
                if isinstance(child, IndexableSpatialObject)
                else child.mbr.min_coordinates[0]
                if isinstance(child, Node) and child.mbr
                else float('inf')
            )
        )
        half = len(orig) // 2
        left = orig[:half]
        right = orig[half:]
        node.children = left
        new_node = Node(children=right, parent=node.parent)
        # fix parent links for child nodes
        for child in new_node.children:
            if isinstance(child, Node):
                child.parent = new_node
        for child in node.children:
            if isinstance(child, Node):
                child.parent = node
        # update mbrs for both nodes after the split
        node.update_mbr()
        new_node.update_mbr()
        return new_node

    def _adjust_tree(self, node: Node) -> None:
        """
        Walk up the tree from a node, splitting overfull nodes and updating MBRs.
        
        This maintains the R-tree invariants after insertion.
        """
        current = node
        while current is not None:
            # ensure current's mbr reflects its children
            current.update_mbr()

            if len(current.children) > self.node_capacity:
                new_node = self._split_node(current)
                if current.parent is None:
                    new_root = Node(children=[current, new_node], parent=None)
                    current.parent = new_root
                    new_node.parent = new_root
                    self.root = new_root
                    # set MBR for new root
                    new_root.update_mbr()
                else:
                    current.parent.children.append(new_node)
                    new_node.parent = current.parent
                    # parent's mbr will be fixed in next loop iteration

            current = current.parent

    def _find_leaf(self, node: Node, point: IndexableSpatialObject) -> Optional[Node]:
        """
        Find the leaf node containing a specific point.
        
        Returns None if the point is not found in the tree.
        """
        if len(node.children) == 0:
            return None
        if node.is_leaf():
            if point in node.children:
                return node
            return None
        for child in node.children:
            if isinstance(child, Node):
                child_mbr = child.mbr
                # Check if the point's MBR intersects with the child's MBR
                if child_mbr:
                    point_mbr = point.mbr
                    if child_mbr.intersects(point_mbr):
                        result = self._find_leaf(child, point)
                        if result:
                            return result
        return None

    def _condense_tree(self, node: Node) -> None:
        """
        Handle underfull nodes after deletion by removing and reinserting.
        
        Walks up from a node, removing any underfull nodes and reinserting
        their points to maintain tree balance.
        """
        insert_queue: List[IndexableSpatialObject] = []
        while node is not None:
            if len(node.children) < (self.node_capacity // 2):
                if node.parent:
                    try:
                        node.parent.children.remove(node)
                    except ValueError:
                        pass
                    for child in node.children:
                        if isinstance(child, Node):
                            insert_queue.extend(list(child.all_points()))
                        else:
                            insert_queue.append(child)
            node = node.parent
        # reinsert collected points
        for item in reversed(insert_queue):
            self.insert(item)
        # after reinserts, ensure root mbr is consistent
        if self.root:
            self.root.update_mbr()

    def delete(self, point: IndexableSpatialObject) -> None:
        """
        Remove a point from the R-tree.
        
        If the point exists multiple times, only one occurrence is removed.
        Does nothing if the point is not found.
        """
        leaf = self._find_leaf(self.root, point)
        if leaf is not None:
            try:
                leaf.children.remove(point)
            except ValueError:
                return
            # update leaf mbr and then condense
            leaf.update_mbr()
            self._condense_tree(leaf)

        if len(self.root.children) == 1 and isinstance(self.root.children[0], Node):
            self.root = self.root.children[0]
            self.root.parent = None
            self.root.update_mbr()

    def insert(self, point: IndexableSpatialObject) -> None:
        """
        Insert a point into the R-tree.
        
        The point is added to the most appropriate leaf, and the tree
        structure is adjusted as needed to maintain invariants.
        """
        leaf = self._choose_leaf(point)
        leaf.children.append(point)
        leaf.update_mbr()
        self._adjust_tree(leaf)

    def all_points(self) -> List[IndexableSpatialObject]:
        return list(self.root.all_points())

    def size(self) -> int:
        return len(self.all_points())
    
    def _search_intersections(
        self,
        node: Node,
        query_mbr: BoundingBox,
        matches: List[IndexableSpatialObject],
    ) -> None:
        if not node.children or node.mbr is None:
            return
        if not node.mbr.intersects(query_mbr):
            return

        if node.is_leaf():
            for child in node.children:
                if isinstance(child, Node):
                    raise RuntimeError("A leaf node cannot contain Node objects.")
                child_mbr = child.mbr
                if child_mbr.intersects(query_mbr):
                    matches.append(child)
            return

        for child in node.children:
            if isinstance(child, Node):
                self._search_intersections(child, query_mbr, matches)
    
    def intersection_query(self, geometry: IndexableSpatialObject) -> List[IndexableSpatialObject]:
        """
        Return geometries which intersect with the query geometry.
        """
        if self.root is None or not self.root.children:
            return []
        if not self.root.mbr.intersects(geometry.mbr):
            return []
        matches: List[IndexableSpatialObject] = []
        self._search_intersections(self.root, geometry.mbr, matches)
        drop_indices = []
        for i, match in enumerate(matches):
            if not match.intersects(geometry):
                drop_indices.append(i)
        for index in reversed(drop_indices):
            del matches[index]
        return matches
    
    def nearest_neighbor_query(self, point: NDPoint) -> Optional[IndexableSpatialObject]:
        """
        Return the nearest neighbor to the query point using the single-pass-algorithm.

        It is sufficient to return the closest neighbor according to the MBR distance.
        """
        if self.root is None or not self.root.children:
            return None
        
        return sorted(self.root.all_points(), key=lambda p: p.mbr.minimum_distance_to(point))[0]
