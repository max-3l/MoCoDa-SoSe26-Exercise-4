"""
Data Models Module

This module exports the core spatial and high-dimensional data models used throughout the application.

These models define the geometric entities (such as Points, LineStrings, and Polygons) 
and bounding boxes MBR required for building spatial indices like the R-Tree 
and performing operations such as spatial joins and nearest neighbor searches.
"""
from backend.data.ndShapes import MBR, SpatioTemporalObject, Point, LineString, Polygon, MultiPolygon, MultiLineString, NDPoint, BoundingBox, IndexableSpatialObject

__all__ = ["MBR", "SpatioTemporalObject", "Point", "LineString", "Polygon", "MultiPolygon", "MultiLineString", "NDPoint", "BoundingBox", "Indexable"]
