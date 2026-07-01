"""
Data structures for multi-dimensional shapes and spatial objects.

This module provides the core data models used for spatial indexing and
high-dimensional vector search. It includes base classes for bounding boxes
and indexable objects, as well as concrete implementations for 2D spatial
geometries (Points, Lines, Polygons) and N-dimensional points used in
vector embeddings.
"""
from collections.abc import Sequence
from typing import Optional, Union

import numpy as np
from shapely.geometry import (
    LineString as ShapelyLineString,
    MultiLineString as ShapelyMultiLineString,
    MultiPolygon as ShapelyMultiPolygon,
    Point as ShapelyPoint,
    Polygon as ShapelyPolygon,
)
from shapely.geometry.base import BaseGeometry


CoordinateArray = np.ndarray


def _as_coordinate_array(values: Sequence[float]) -> CoordinateArray:
    coordinate = np.asarray(values, dtype=float)
    if coordinate.ndim != 1:
        raise ValueError("Coordinates must be one-dimensional sequences.")
    if coordinate.size == 0:
        raise ValueError("Coordinates must contain at least one dimension.")
    return coordinate


def _normalize_coordinates(coordinates: Sequence[Sequence[float]]) -> CoordinateArray:
    normalized = np.asarray(coordinates, dtype=float)
    if normalized.size == 0:
        raise ValueError("At least one coordinate is required.")

    if normalized.ndim == 1:
        normalized = normalized.reshape(1, -1)
    elif normalized.ndim != 2:
        raise ValueError("Coordinates must be a one- or two-dimensional sequence.")

    if normalized.shape[1] == 0:
        raise ValueError("Coordinates must contain at least one dimension.")

    return normalized


def _close_ring(ring: CoordinateArray) -> CoordinateArray:
    if ring.shape[0] < 3:
        raise ValueError("Polygon requires at least three coordinates.")
    if not np.array_equal(ring[0], ring[-1]):
        ring = np.vstack([ring, ring[0]])
    return ring


def _normalize_polygon_rings(coordinates: Sequence) -> tuple[CoordinateArray, list[CoordinateArray]]:
    if coordinates is None or len(coordinates) == 0:
        raise ValueError("Polygon requires coordinates.")

    first_item = coordinates[0]
    if not isinstance(first_item, Sequence):
        raise ValueError("Polygon coordinates must be a ring or a list of rings.")

    # Accept either a direct ring [[x, y], ...] or GeoJSON-style rings [[[x, y], ...], ...].
    if len(first_item) > 0 and isinstance(first_item[0], Sequence):
        rings = [_close_ring(_normalize_coordinates(ring_coordinates)) for ring_coordinates in coordinates]
    else:
        rings = [_close_ring(_normalize_coordinates(coordinates))]

    if not rings:
        raise ValueError("Polygon requires at least one ring.")

    return rings[0], rings[1:]


def _coordinates_to_tuples(coordinates: CoordinateArray) -> list[tuple[float, ...]]:
    return [tuple(float(value) for value in row) for row in coordinates]


def _bbox_intersects(min_a: CoordinateArray, max_a: CoordinateArray, min_b: CoordinateArray, max_b: CoordinateArray) -> bool:
    if min_a.shape != min_b.shape:
        return False
    return bool(np.all(min_a <= max_b) and np.all(min_b <= max_a))


class BoundingBox:
    """
    Abstract base class representing a bounding box in an arbitrary number of dimensions.

    A bounding box is defined by its minimum and maximum coordinates along each axis.
    It provides essential operations for spatial indexing, such as calculating area,
    determining intersection, and enlarging the box to include other objects.
    """
    min_coordinates: CoordinateArray
    max_coordinates: CoordinateArray

    def area(self) -> float:
        """
        Calculate the n-dimensional volume (or area in 2D) of this bounding box.

        Returns:
            float: The computed area/volume.
        """
        raise NotImplementedError

    def enlarged_area_with(self, other: Union["BoundingBox", "IndexableSpatialObject"]) -> float:
        """
        Calculate the increase in area if this bounding box were enlarged to include another object.

        This is a critical heuristic used in R-Tree insertion (e.g., the ChooseLeaf algorithm)
        to determine the optimal node for placing a new object. By minimizing the enlarged area,
        the tree keeps bounding boxes tight and reduces overlap.

        Args:
            other (Union[BoundingBox, IndexableSpatialObject]): The object to hypothetically include.

        Returns:
            float: The difference between the enlarged area and the current area.
        """
        raise NotImplementedError

    def enlarge_with(self, other: Union["BoundingBox", "IndexableSpatialObject"]) -> "BoundingBox":
        """
        Create a new bounding box that minimally encloses both this bounding box and another object.

        Args:
            other (Union[BoundingBox, IndexableSpatialObject]): The object to include.

        Returns:
            BoundingBox: A new bounding box encompassing both.
        """
        raise NotImplementedError

    def intersects(self, other: Union["BoundingBox", "IndexableSpatialObject"]) -> bool:
        """
        Check if this bounding box intersects with another bounding box or spatial object.

        Args:
            other (Union[BoundingBox, IndexableSpatialObject]): The object to check intersection against.

        Returns:
            bool: True if the bounding boxes intersect, False otherwise.
        """
        raise NotImplementedError

    def minimum_distance_to(self, other: "NDPoint") -> float:
        """
        Calculate the minimum distance between this bounding box and a Point.

        Args:
            other (NDPoint): The other point to calculate distance to.

        Returns:
            float: The minimum distance between the two bounding boxes.
        """
        raise NotImplementedError

    def maximum_distance_to(self, other: "NDPoint") -> float:
        """
        Calculate the maximum distance between this bounding box and a Point.

        Args:
            other (NDPoint): The other point to calculate distance to.

        Returns:
            float: The maximum distance between the two bounding boxes.
        """
        raise NotImplementedError

    def to_json_dict(self) -> dict:
        """
        Serialize the bounding box to a JSON-compatible dictionary.

        Returns:
            dict: The serialized representation.
        """
        raise NotImplementedError


class IndexableSpatialObject:
    """
    Abstract base class for any object that can be indexed by our spatial/multi-dimensional trees.

    Every indexable object must have a defined Minimum Bounding Rectangle (MBR) and the
    ability to check for exact intersection with another object.

    Attributes:
        name (str): A unique identifier or name for the object.
        coordinates (CoordinateArray): The raw coordinates defining the object.
        mbr (BoundingBox): The Minimum Bounding Rectangle/Box that entirely encloses the object.
        extras (dict): Additional metadata or properties associated with the object.
    """
    name: str
    coordinates: CoordinateArray
    mbr: BoundingBox
    extras: dict

    def intersects(self, other: "IndexableSpatialObject") -> bool:
        """
        Determine if this spatial object exactly intersects with another spatial object.

        This method typically involves a two-step filter-and-refine process:
        1. Checking if their MBRs intersect (fast).
        2. If they do, performing a detailed exact geometric intersection check (slower).

        Args:
            other (IndexableSpatialObject): The other object to check for intersection.

        Returns:
            bool: True if the actual geometries of the two objects intersect.
        """
        raise NotImplementedError

class IndexableSpatioTemporalObject(IndexableSpatialObject):
    """
    Abstract base class for any object that can be indexed by our spatiotemporal index.

    Every indexable object must have a defined Minimum Bounding Rectangle (MBR) and the
    ability to check for exact intersection with another object.

    Attributes:
        name (str): A unique identifier or name for the object.
        coordinates (CoordinateArray): The raw coordinates defining the object.
        mbr (BoundingBox): The Minimum Bounding Rectangle/Box that entirely encloses the object.
        insertion_time (int): A timestamp representing when the object was inserted, used for spatiotemporal indexing.
        deletion_time (Optional[int]): A timestamp representing when the object was deleted, used for spatiotemporal indexing.
        extras (dict): Additional metadata or properties associated with the object.
    """
    insertion_time: int
    deletion_time: Optional[int]

    def intersects(self, other: "IndexableSpatioTemporalObject") -> bool:
        """
        Determine if this spatiotemporal object exactly intersects with another spatiotemporal object.

        This method typically involves a two-step filter-and-refine process:
        1. Checking if their MBRs intersect (fast).
        2. If they do, performing a detailed exact geometric intersection check (slower).

        Args:
            other (IndexableSpatioTemporalObject): The other object to check for intersection.

        Returns:
            bool: True if the actual geometries of the two objects intersect.
        """
        raise NotImplementedError

class MBR(BoundingBox):
    """
    Minimum Bounding Rectangle (MBR) for spatial geometries.

    This class represents a axis-aligned bounding box. It is the core spatial
    abstraction used by the R-Tree to group and index complex spatial objects like
    Polygons and LineStrings or Points with extends.
    """
    def __init__(self, min_coordinates: Sequence[float], max_coordinates: Sequence[float]):
        self.min_coordinates = np.asarray(min_coordinates, dtype=float)
        self.max_coordinates = np.asarray(max_coordinates, dtype=float)

        if self.min_coordinates.ndim != 1 or self.max_coordinates.ndim != 1:
            raise ValueError("MBR bounds must be one-dimensional sequences.")
        if self.min_coordinates.shape != self.max_coordinates.shape:
            raise ValueError("MBR bounds must have the same dimensionality.")

    @classmethod
    def from_coordinates(cls, coordinates: Sequence[Sequence[float]]) -> "MBR":
        normalized = _normalize_coordinates(coordinates)
        min_coordinates = np.min(normalized, axis=0)
        max_coordinates = np.max(normalized, axis=0)
        return cls(min_coordinates, max_coordinates)

    def intersects(self, other: Union["BoundingBox", "IndexableSpatialObject"]) -> bool:
        if not isinstance(other, BoundingBox):
            other = other.mbr
        return _bbox_intersects(self.min_coordinates, self.max_coordinates, other.min_coordinates, other.max_coordinates)

    def area(self) -> float:
        """Calculate the area or volume of the MBR."""
        return float(np.prod(self.max_coordinates - self.min_coordinates))

    def enlarged_area_with(self, other: Union["BoundingBox", "IndexableSpatialObject"]) -> float:
        """
        Calculate the area increase if this MBR is expanded to include `other`.
        Used heavily in R-Tree node splitting and choosing leaves.
        """
        return float(self.enlarge_with(other).area() - self.area())

    def enlarge_with(self, other: Union["BoundingBox", "IndexableSpatialObject"]) -> "MBR":
        """Create a new MBR that contains both this MBR and the `other` object's MBR."""
        if not isinstance(other, BoundingBox):
            other = MBR.from_coordinates(other.coordinates)
        if self.min_coordinates.shape != other.min_coordinates.shape:
            raise ValueError("MBR bounds must have the same dimensionality.")

        combined_min = np.minimum(self.min_coordinates, other.min_coordinates)
        combined_max = np.maximum(self.max_coordinates, other.max_coordinates)

        return MBR(combined_min, combined_max)

    def minimum_distance_to(self, other: "NDPoint") -> float:
        min_distance = np.maximum(0, np.maximum(other.coordinates - self.max_coordinates, self.min_coordinates - other.coordinates))
        return float(np.linalg.norm(min_distance))

    def maximum_distance_to(self, other: "NDPoint") -> float:
        midpoint = (self.min_coordinates + self.max_coordinates) / 2
        farthest_corner = np.where(other.coordinates <= midpoint, self.max_coordinates, self.min_coordinates)
        return float(np.linalg.norm(farthest_corner - other.coordinates))

class NDPoint(IndexableSpatialObject):
    """
    An N-Dimensional Point representing a dense vector embedding.

    Used to store high-dimensional features like semantic text embeddings of apartment
    descriptions. It behaves as an indexable spatial object so it can be inserted into
    the generalized R-Tree or other multi-dimensional index structures like LSH.
    """
    def __init__(self, name: str, coordinates: Sequence[float], extras: dict=None):
        self.name = name
        self.coordinates = _as_coordinate_array(coordinates)
        self.mbr = MBR.from_coordinates([self.coordinates])
        self.extras = extras if extras is not None else {}

    def intersects(self, other: "NDPoint") -> bool:
        return np.array_equal(self.coordinates, other.coordinates)

    def to_json_dict(self) -> dict:
        return {
            "name": self.name,
            "coordinates": self.coordinates.tolist(),
            "extras": self.extras,
        }

class SpatioTemporalObject(IndexableSpatioTemporalObject):
    """
    Base class for 2D and 3D geographic/spatial objects backed by Shapely geometries.

    Provides the standard operations for evaluating exact spatial relationships
    (e.g., intersections) by leveraging Shapely's DE-9IM implementations after
    initially filtering candidates via their MBRs.
    """
    coordinates: CoordinateArray
    mbr: MBR
    insertion_time: int
    deletion_time: Optional[int]
    extras: dict
    _shape: BaseGeometry

    def intersects(self, other: "SpatioTemporalObject") -> bool:
        """
        Check for exact spatial intersection with another SpatialObject.

        Optimized by first checking if the MBRs intersect. Only if they do is
        the more expensive exact geometry intersection computed via Shapely.
        """
        if not self.mbr.intersects(other.mbr):
            return False
        return bool(self._shape.intersects(other._shape))

    def to_geojson_geometry(self) -> dict:
        raise NotImplementedError

    def to_geojson_feature(self) -> dict:
        properties = {}
        if hasattr(self, "name"):
            properties["name"] = getattr(self, "name")
            if self.extras:
                properties.update(self.extras)
            if self.insertion_time is not None:
                properties["insertion_time"] = self.insertion_time
            if self.deletion_time is not None:
                properties["deletion_time"] = self.deletion_time

        return {
            "type": "Feature",
            "geometry": self.to_geojson_geometry(),
            "properties": properties,
        }


class Point(SpatioTemporalObject):
    """
    A spatial Point, typically representing an exact address coordinate.
    """
    def __init__(self, name: str, coordinates: Sequence[float], extend: float=0.0, insertion_time: int=0, deletion_time: Optional[int]=None):
        """
        If extend is provided, the point will be represented as a small circle/sphere (buffer)
        around the coordinates with the given radius (extend). This allows for intersection
        checks that consider a certain area around the point rather than just the exact coordinates.
        """
        self.extras = {}
        self.name = name
        self.coordinates = _as_coordinate_array(coordinates)
        self._shape = ShapelyPoint(tuple(float(value) for value in self.coordinates))
        self.geometry = self
        self.extend = extend
        self.insertion_time = insertion_time
        self.deletion_time = deletion_time
        # For points, we can create a small MBR around the point if an extend is provided, otherwise the MBR will just be the point itself.
        if self.extend > 0:
            self._shape = self._shape.buffer(self.extend)
            min_coordinates = self.coordinates - self.extend
            max_coordinates = self.coordinates + self.extend
            self.mbr = MBR(min_coordinates, max_coordinates)
        else:
            self.mbr = MBR.from_coordinates([self.coordinates])

    def to_geojson_geometry(self) -> dict:
        return {
            "type": "Point",
            "coordinates": self.coordinates.tolist(),
        }


class LineString(SpatioTemporalObject):
    """
    A spatial LineString, typically representing a street segment.
    """
    def __init__(self, name: str, coordinates: Sequence[Sequence[float]], insertion_time: int=0, deletion_time: Optional[int]=None):
        self.extras = {}
        self.name = name
        self.coordinates = _normalize_coordinates(coordinates)
        if self.coordinates.shape[0] < 2:
            raise ValueError("LineString requires at least two coordinates.")
        self.projected_coordinates = self.coordinates[:, :3] if self.coordinates.shape[1] >= 3 else self.coordinates
        self._shape = ShapelyLineString(_coordinates_to_tuples(self.coordinates))
        self.geometry = self
        self.mbr = MBR.from_coordinates(self.coordinates)

        self.insertion_time = insertion_time
        self.deletion_time = deletion_time

    def to_geojson_geometry(self) -> dict:
        return {
            "type": "LineString",
            "coordinates": self.coordinates.tolist(),
        }


class MultiLineString(SpatioTemporalObject):
    """
    A collection of 2D spatial LineStrings, representing disconnected street segments.
    """
    def __init__(self, name: str, coordinates: Sequence, insertion_time: int=0, deletion_time: Optional[int]=None):
        self.extras = {}
        self.name = name
        self.lines = [
            LineString(name=f"{name}_{index}", coordinates=line_coordinates, insertion_time=insertion_time, deletion_time=deletion_time)
            for index, line_coordinates in enumerate(coordinates)
        ]

        if not self.lines:
            raise ValueError("MultiLineString requires at least one line.")

        self.coordinates = np.vstack([line.coordinates for line in self.lines])
        self._shape = ShapelyMultiLineString([_coordinates_to_tuples(line.coordinates) for line in self.lines])
        self.geometry = self
        self.mbr = MBR.from_coordinates(self.coordinates)
        self.insertion_time = insertion_time
        self.deletion_time = deletion_time

    def to_geojson_geometry(self) -> dict:
        return {
            "type": "MultiLineString",
            "coordinates": [line.coordinates.tolist() for line in self.lines],
        }


class Polygon(SpatioTemporalObject):
    """
    A 2D spatial Polygon, typically representing an area like a district or isochrone.
    """
    def __init__(self, name: str, coordinates: Sequence[Sequence[float]], insertion_time: int=0, deletion_time: Optional[int]=None):
        self.extras = {}
        self.name = name
        exterior_ring, interior_rings = _normalize_polygon_rings(coordinates)
        self.coordinates = exterior_ring
        self.interior_rings = interior_rings
        self.projected_coordinates = self.coordinates[:, :3] if self.coordinates.shape[1] >= 3 else self.coordinates
        self._shape = ShapelyPolygon(
            shell=_coordinates_to_tuples(self.coordinates),
            holes=[_coordinates_to_tuples(ring) for ring in self.interior_rings] if self.interior_rings else None,
        )
        self.geometry = self
        all_polygon_coordinates = [self.coordinates, *self.interior_rings]
        self.mbr = MBR.from_coordinates(np.vstack(all_polygon_coordinates))
        self.insertion_time = insertion_time
        self.deletion_time = deletion_time

    def to_geojson_geometry(self) -> dict:
        rings = [self.coordinates.tolist()]
        rings.extend(ring.tolist() for ring in self.interior_rings)
        return {
            "type": "Polygon",
            "coordinates": rings,
        }


class MultiPolygon(SpatioTemporalObject):
    """
    A collection of spatial Polygons.
    """
    def __init__(self, name: str, coordinates: Sequence, insertion_time: int=0, deletion_time: Optional[int]=None):
        self.extras = {}
        self.name = name
        self.polygons = [
            Polygon(name=f"{name}_{index}", coordinates=polygon_coordinates, insertion_time=insertion_time, deletion_time=deletion_time)
            for index, polygon_coordinates in enumerate(coordinates)
        ]

        if not self.polygons:
            raise ValueError("MultiPolygon requires at least one polygon.")

        self.coordinates = np.vstack([polygon.coordinates for polygon in self.polygons])
        self._shape = ShapelyMultiPolygon([polygon._shape for polygon in self.polygons])
        self.geometry = self
        all_polygon_coordinates = [
            ring
            for polygon in self.polygons
            for ring in [polygon.coordinates, *polygon.interior_rings]
        ]
        self.mbr = MBR.from_coordinates(np.vstack(all_polygon_coordinates))
        self.insertion_time = insertion_time
        self.deletion_time = deletion_time

    def to_geojson_geometry(self) -> dict:
        return {
            "type": "MultiPolygon",
            "coordinates": [polygon.to_geojson_geometry()["coordinates"] for polygon in self.polygons],
        }


PolyString = LineString
