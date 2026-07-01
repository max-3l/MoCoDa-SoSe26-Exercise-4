from typing import List, Union
from backend.data.data import get_data

from backend.data.models import SpatioTemporalObject
from backend.indices.spatial.rtree import RTree

def single_object_intersection_filter(
        query: SpatioTemporalObject,
        data: List[SpatioTemporalObject],
        tracker_id=None) -> List[SpatioTemporalObject]:
    result = []
    for obj in data:
        if query.mbr.intersects(obj.geometry.mbr) and query.geometry.intersects(obj.geometry):
            result.append(obj)
        if tracker_id is not None:
            get_data().progress_trackers[tracker_id]["query_points"]["processed"] += 1
    return result

def multiple_objects_intersection_filter(
        queries: List[SpatioTemporalObject],
        data: List[SpatioTemporalObject],
        tracker_id=None) -> List[SpatioTemporalObject]:
    result = set()
    if tracker_id is not None:
        get_data().progress_trackers[tracker_id] = {
            "query_polygons": {
                "total": len(queries),
                "processed": 0,
            },
            "query_points": {
                "total": len(data),
                "processed": 0,
            }
        }
    for query in queries:
        get_data().progress_trackers[tracker_id]["query_points"]["processed"] = 0
        result.update(single_object_intersection_filter(query, data, tracker_id=tracker_id))
        if tracker_id is not None:
            get_data().progress_trackers[tracker_id]["query_polygons"]["processed"] += 1

    return list(result)


def indexed_object_intersection_filter(query: SpatioTemporalObject, index: RTree) -> List[SpatioTemporalObject]:
    return index.intersection_query(query)

def indexed_multiple_objects_intersection_filter(
        queries: List[SpatioTemporalObject],
        index: RTree,
        tracker_id=None) -> List[SpatioTemporalObject]:
    if tracker_id is not None:
        get_data().progress_trackers[tracker_id] = {
            "query_polygons": {
                "total": len(queries),
                "processed": 0,
            }
        }
    result = set()
    for query in queries:
        result.update(indexed_object_intersection_filter(query, index))
        if tracker_id is not None:
            get_data().progress_trackers[tracker_id]["query_polygons"]["processed"] += 1
    return list(result)
