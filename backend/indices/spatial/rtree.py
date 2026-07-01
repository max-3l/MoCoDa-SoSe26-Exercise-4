from dataclasses import dataclass, field
import math
from typing import Iterable, List, Optional, Union

import numpy as np

from backend.data.models import IndexableSpatialObject, BoundingBox, NDPoint

@dataclass
class Node:
    """Represents an internal or leaf node in the R-tree."""
    children: List[Union["Node", IndexableSpatialObject]] = field(default_factory=list)

    mbr: Optional[BoundingBox] = None

    def update_mbr(self) -> None:
        """
        Recompute this node's MBR from its children.

        Only this node's MBR is updated; callers that change a node are
        responsible for refreshing the MBRs of its ancestors along the
        traversal path.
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

    def all_nodes(self) -> Iterable["Node"]:
        """Recursively yield all nodes in this subtree."""
        yield self
        for child in self.children:
            if isinstance(child, Node):
                yield from child.all_nodes()

    def minmax_distance_to(self, other: "NDPoint") -> float:
        """
        Compute the minimum of the maximum distances from this node's MBR to a given point.
        """
        midpoint = (self.mbr.min_coordinates + self.mbr.max_coordinates) / 2
        nearest_face = np.where(other.coordinates <= midpoint, self.mbr.min_coordinates, self.mbr.max_coordinates)
        farthest_vertex = np.where(other.coordinates <= midpoint, self.mbr.max_coordinates, self.mbr.min_coordinates)
        near_squared = np.square(other.coordinates - nearest_face)
        far_squared = np.square(other.coordinates - farthest_vertex)
        total_far = float(np.sum(far_squared))
        minmax_squared = np.min(total_far - far_squared + near_squared)
        return float(np.sqrt(minmax_squared))

    def __hash__(self) -> int:
        """
        Compute a hash value for this Node based on its children and MBR.

        Returns:
            int: The computed hash value.
        """
        child_hashes = tuple(hash(child) for child in self.children)
        mbr_hash = hash(self.mbr) if self.mbr else 0
        return hash((child_hashes, mbr_hash))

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
        self.root: Node = Node(children=[])
        self.node_capacity: int = node_capacity

    def all_items(self) -> List[IndexableSpatialObject]:
        """Return a list of all spatial objects stored in the R-tree."""
        return list(self.root.all_points())

    def bulk_load(self, points: List[IndexableSpatialObject]) -> None:
        """
        Bulk load points into the R-tree using a the Sort Tile Recursive (STR) algorithm.
        """
        if not points:
            self.root = Node(children=[])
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
                    leaf = Node(children=sl[i:i + self.node_capacity])
                    leaf.update_mbr()
                    leaf_nodes.append(leaf)
            return leaf_nodes

        current_nodes = recursive_build(points)
        while len(current_nodes) != 1:
            current_nodes = recursive_build(current_nodes)
        self.root = current_nodes[0]

    def _choose_leaf(self, point: IndexableSpatialObject, level: int = -1) -> List[Node]:
        """
        Find the best leaf node to insert a point and return the root-to-leaf path.

        Traverses the tree, choosing at each level the child whose MBR
        needs the least enlargement to accommodate the point.

        Returns:
            The list of nodes from the root down to the chosen leaf.
        """
        current_level = 0
        current_node = self.root
        path: List[Node] = [current_node]
        while not (current_node.is_leaf() or len(current_node.children) == 0):
            chosen = None
            best_increase = float('inf')
            if level != -1:
                if current_level == level:
                    break
            current_level += 1
            for node in current_node.children:
                node_mbr = node.mbr if isinstance(node, Node) else None
                if node_mbr is None:
                    continue
                increase = node_mbr.enlarged_area_with(point if not isinstance(point, Node) else point.mbr)
                if increase < best_increase or (
                    increase == best_increase
                    and chosen is not None
                    and node_mbr.area() < chosen.mbr.area()
                ):
                    chosen = node
                    best_increase = increase

            assert chosen is not None, "Should always find a child node"
            path.append(chosen)
            current_node = chosen
        return path

    def _split_node(self, node: Node) -> Node:
        """
        Split an overfull node into two nodes.
        
        Uses a simple linear split: divides children into two halves by their MBRs minimum x coordinate.
        Returns the newly created sibling node; linking it into the parent is the caller's responsibility.
        """
        orig = list(node.children)
        orig.sort(
            key=lambda child: (
                child.mbr.min_coordinates[0]
                if child.mbr is not None
                else float('inf')
            )
        )
        half = len(orig) // 2
        node.children = orig[:half]
        new_node = Node(children=orig[half:])

        node.update_mbr()
        new_node.update_mbr()
        return new_node

    def _adjust_tree(self, path: List[Node]) -> None:
        """
        Walk up the root-to-leaf path, splitting overfull nodes and updating MBRs.

        This maintains the R-tree invariants after insertion.
        """
        for i in reversed(range(0, len(path))):
            current = path[i]
            if len(current.children) > self.node_capacity:
                new_node = self._split_node(current)
                if i == 0:
                    new_root = Node(children=[current, new_node])
                    self.root = new_root
                    # set MBR for new root
                    new_root.update_mbr()
                else:
                    parent = path[i - 1]
                    if new_node not in parent.children:
                        parent.children.append(new_node)
            else:
                current.update_mbr()

    def _find_leaf(self, node: Node, point: IndexableSpatialObject, current_path: Optional[List[Node]] = None) -> Optional[List[Node]]:
        """
        Find the leaf node containing a specific point and return the path to it.

        Returns None if the point is not found in the tree.
        """
        if current_path is None:
            current_path = [node]
        if len(node.children) == 0:
            return None
        if node.is_leaf():
            if point in node.children:
                return current_path
            return None
        for child in node.children:
            if child.mbr.intersects(point.mbr):
                result = self._find_leaf(child, point, current_path + [child])
                if result is not None:
                    return result
        return None

    def _condense_tree(self, path: List[Node]) -> None:
        """
        Handle underfull nodes after deletion by removing and reinserting.

        Walks up the root-to-leaf path, removing any underfull node from its
        parent and reinserting its points to maintain tree balance.
        """
        insert_queue: List[IndexableSpatialObject] = []
        for i in reversed(range(0, len(path))):
            node = path[i]
            if i > 0 and len(node.children) < (self.node_capacity // 2):
                parent = path[i - 1]
                parent.children.remove(node)
                insert_queue.extend([(child, i if not node.is_leaf() else -1) for child in node.children])
            else:
                node.update_mbr()

        level_increase = 0
        for item, level in reversed(insert_queue):
            new_root =self._insert_at_level(item, level=level+level_increase if level != -1 else -1)
            if new_root:
                level_increase += 1

    def delete(self, point: IndexableSpatialObject) -> None:
        """
        Remove a point from the R-tree.
        
        If the point exists multiple times, only one occurrence is removed.
        Does nothing if the point is not found.
        """
        path = self._find_leaf(self.root, point)
        if path is not None:
            leaf = path[-1]
            leaf.children.remove(point)
            self._condense_tree(path)

        if len(self.root.children) == 1 and isinstance(self.root.children[0], Node):
            self.root = self.root.children[0]
            self.root.update_mbr()
    
    def _insert_at_level(self, insertable: Union[Node, IndexableSpatialObject], level: int) -> bool:
        """
        Insert a point or node into the R-tree at the specified level.

        If level is -1, the insertable is added to the appropriate leaf.
        If level is specified, the insertable is added to the node at that level.

        Returns:
            bool: True if the root has changed (indicating a split at the root level),
                  False otherwise.
        """
        path = self._choose_leaf(insertable, level=level)
        target_node = path[-1]
        target_node.children.append(insertable)
        previous_root = path[0]
        self._adjust_tree(path)
        return previous_root is not self.root  # Return True if the root has changed, indicating a split at the root level.

    def insert(self, point: IndexableSpatialObject) -> None:
        """
        Insert a point into the R-tree.
        
        The point is added to the most appropriate leaf, and the tree
        structure is adjusted as needed to maintain invariants.
        """
        self._insert_at_level(point, level=-1)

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

        nearest_obj, _ = self._nearest_neighbor_search(self.root, point, None, math.inf)
        return nearest_obj

    def _nearest_neighbor_search(self, node: Node, point: NDPoint, nearest_obj: Optional[IndexableSpatialObject], nearest_distance: Optional[float]) -> tuple[Optional[IndexableSpatialObject], Optional[float]]:
        ""
        if node.is_leaf():
            for child in node.children:
                if isinstance(child, Node):
                    raise RuntimeError("A leaf node cannot contain Node objects.")
                dist = child.mbr.minimum_distance_to(point)
                if dist <= nearest_distance:
                    nearest_distance = dist
                    nearest_obj = child
        else:
            branch_list: List[tuple[float, float, Node]] = []
            for child in node.children:
                if not isinstance(child, Node) or child.mbr is None:
                    continue
                min_dist = child.mbr.minimum_distance_to(point)
                # sometimes floating point errors can cause minimax distance to be smaller than minimum distance, which is not possible
                # so we take the maximum of the two, as mimmax is always greater than or equal to minimum distance
                minmax_dist = max(child.minmax_distance_to(point), min_dist)
                branch_list.append((min_dist, minmax_dist, child))
            if not branch_list:
                return nearest_obj, nearest_distance

            branch_list.sort(key=lambda branch: branch[0])

            smallest_minmax = min(minmax_dist for _, minmax_dist, _ in branch_list)
            branch_list = [branch for branch in branch_list if branch[0] <= smallest_minmax] # downward pruning 1

            for min_dist, _, child in branch_list:
                if min_dist > nearest_distance: # upward pruning
                    break
                nearest_obj, nearest_distance = self._nearest_neighbor_search(child, point, nearest_obj, nearest_distance)

        return nearest_obj, nearest_distance
