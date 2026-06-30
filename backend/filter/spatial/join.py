from typing import List

from tqdm.asyncio import tqdm

from backend.data.ndShapes import SpatialObject
from backend.indices.spatial.rtree import RTree

def indexed_spatial_join(
    indexed_geometries_a: RTree,
    indexed_geometries_b: RTree
) -> List[tuple[SpatialObject, SpatialObject]]:
    if not indexed_geometries_a.root or not indexed_geometries_a.root or len(indexed_geometries_a.root.children) == 0 or len(indexed_geometries_b.root.children) == 0:
        return []
    try:
        return indexed_spatial_join_synchronized_tree_traversal(indexed_geometries_a, indexed_geometries_b)
    except NotImplementedError:
        print("Synchronized tree traversal not implemented. Falling back to naive spatial join.")
        return indexed_spatial_join_naive(indexed_geometries_a, indexed_geometries_b)

def indexed_spatial_join_naive(
    indexed_geometries_a: RTree,
    indexed_geometries_b: RTree
) -> List[tuple[SpatialObject, SpatialObject]]:
    if not indexed_geometries_a.root or not indexed_geometries_a.root or len(indexed_geometries_a.root.children) == 0 or len(indexed_geometries_b.root.children) == 0:
        return []
    result = []
    bar = tqdm()
    for obj_a in indexed_geometries_a.all_items():
        for obj_b in indexed_geometries_b.all_items():
            bar.update(1)
            if obj_a.mbr.intersects(obj_b.mbr) and obj_a.geometry.intersects(obj_b.geometry):
                print(f"Found intersection between {obj_a.name} and {obj_b.name}")
                result.append((obj_a, obj_b))
    return result

def indexed_spatial_join_synchronized_tree_traversal(
        indexed_geometries_a: RTree,
        indexed_geometries_b: RTree
) -> List[tuple[SpatialObject, SpatialObject]]:
    raise NotImplementedError("Synchronized tree traversal not implemented yet.")
