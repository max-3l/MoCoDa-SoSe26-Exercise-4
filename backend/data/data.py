import geopandas as gpd
import json
from dataclasses import dataclass, asdict, field
from functools import lru_cache

from flask import current_app
import time
import os

from fastembed import TextEmbedding
import pandas as pd
from tqdm import tqdm

from backend.data.models import SpatioTemporalObject, Polygon, Point, LineString, MultiPolygon, MultiLineString
from backend.indices.multidim import LSH, RTreeVectorIndexReducedDimensionality, RTreeVectorIndexFullDimensionality
from backend.indices.spatial.rtree import RTree
from backend.indices.spatiotemporal.hrtree import HRTreeIndex
from backend.indices.spatiotemporal.mvrtree import MVRTreeIndex
from backend.indices.spatiotemporal.rtree3d import RTree3DIndex
from typing import Optional, Union

import numpy as np

_EMBEDDING_MODEL: Optional[TextEmbedding] = None

def get_embedding_model() -> TextEmbedding:
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        _EMBEDDING_MODEL = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    return _EMBEDDING_MODEL

@dataclass
class IndexingStatistics:
    total_items: int
    indexing_time_seconds: float

@dataclass
class ApartmentStatistics:
    total_apartments: int
    point_count: int
    polygon_count: int
    polyline_count: int

@dataclass
class POI:
    lat: float
    lon: float
    geometry_id: Optional[str]

@dataclass(eq=False)
class Apartment:
    id: str
    title: str
    description: str
    cold_price: float
    warm_price: float
    deposit: float
    additional_costs: float
    availability_date: str
    insertion_date: str
    deletion_date: Optional[str]
    year_of_construction: int
    size_m2: float
    num_rooms: float
    num_bathrooms: int
    floor: int
    balcony: bool
    built_in_kitchen: bool
    elevator: bool
    cellar: bool
    parking_space: bool
    furnished: bool
    pets_allowed: bool
    type_of_heating: str
    energy_efficiency_class: str
    location_type: str
    address: str
    poi: POI
    tracking_district: str
    geometry: SpatioTemporalObject

    def to_json_dict(self) -> dict:
        all_keys = set(self.__dict__.keys())
        all_keys.remove('geometry')  # Exclude geometry from the default serialization
        payload = {key: getattr(self, key) for key in all_keys}
        payload['poi'] = asdict(self.poi)

        return payload

    def __hash__(self) -> int:
        return hash(self.id)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Apartment):
            return NotImplemented
        return self.id == other.id

def bulk_load_or_insert_rtree(rtree: RTree, items: list[SpatioTemporalObject]):
    try:
        rtree.bulk_load(items)
    except NotImplementedError:
        for item in items:
            rtree.insert(item)

def load_geometries():
    with open('data/geometries.json') as f:
        geometries = json.load(f)
        parsed_geometries = {}
        for key in list(geometries.keys()):
            geom_data = geometries[key]
            if geom_data['type'].upper() == 'POLYGON':
                spatial_object = Polygon(
                    name=key,
                    coordinates=geom_data['coordinates']
                )
            elif geom_data['type'].upper() == 'POINT':
                spatial_object = Point(
                    name=key,
                    coordinates=geom_data['coordinates'],
                    extend=0.0001, # 10meters in coordinates                    
                )
            elif geom_data['type'].upper() == 'LINESTRING':
                spatial_object = LineString(
                    name=key,
                    coordinates=geom_data['coordinates']
                )
            elif geom_data['type'].upper() == 'MULTILINESTRING':
                spatial_object = MultiLineString(
                    name=key,
                    coordinates=geom_data['coordinates']
                )
            elif geom_data['type'].upper() == 'MULTIPOLYGON':
                spatial_object = MultiPolygon(
                    name=key,
                    coordinates=geom_data['coordinates']
                )
            else:
                current_app.logger.error(f"Unsupported geometry type '{geom_data['type']}' for key '{key}'. Skipping.")
                continue
            parsed_geometries[key] = spatial_object
            del geometries[key]  # Remove the original entry to save memory
    return parsed_geometries

def load_station_polygons():
    geojson_objs = gpd.read_file('data/station_polygons.geojson')
    # Convert GeoDataFrame into custom polygon objects

    station_polygons = []

    for idx, row in geojson_objs.iterrows():
        geometry = row['geometry']
        if geometry.geom_type == 'Polygon':
            spatial_object = Polygon(
                name=row['name'],
                coordinates=geometry.exterior.coords[:]
            )
        elif geometry.geom_type == 'MultiPolygon':
            spatial_object = MultiPolygon(
                name=row['name'],
                coordinates=[polygon.exterior.coords[:] for polygon in geometry.geoms]
            )
        else:
            current_app.logger.error(f"Unsupported geometry type '{geometry.geom_type}' for station polygon '{row['name']}'. Skipping.")
            continue
        station_polygons.append(spatial_object)
    return station_polygons

def load_apartments(geometries: dict[str, SpatioTemporalObject]):
    apartments = []
    with open('data/apartments.jsonl') as f:
        for line in f:
            line = line.replace('_tracking_district', 'tracking_district', 1)
            data = json.loads(line)
            poi_data = data.pop('poi')
            poi = POI(lat=poi_data['lat'], lon=poi_data['lon'], geometry_id=poi_data.get('geometry_id', None))
            geometry = geometries.get(poi.geometry_id) if poi.geometry_id is not None else Point(name=f"apartment_{data['id']}", coordinates=[poi.lon, poi.lat], extend=0.0001)

            if geometry.name is not None and geometry.name not in geometries:
                geometries[geometry.name] = geometry

            apartment = Apartment(**data, poi=poi, geometry=geometry)
            geometry.extras['apartments'] = geometry.extras.get('apartments', [])
            geometry.extras['apartments'].append(apartment)  # Link geometry back to apartment for easy retrieval
            apartments.append(apartment)
    return apartments

def load_embeddings(apartments: list['Apartment']) -> np.ndarray:
    emb_path = os.path.join('data', 'embeddings.npy')
    if os.path.exists(emb_path):
        current_app.logger.info("Loading embeddings from cache.")
        return np.load(emb_path)
    current_app.logger.warning("No embeddings file found at %s, using random vectors.", emb_path)
    embs = np.random.randn(len(apartments), 384).astype(np.float32)
    return embs / np.linalg.norm(embs, axis=1, keepdims=True)

def load_spatio_temporal_data():
    BIN_SECONDS = 1 * 60

    df = pd.read_csv('data/flight_data.csv')
    df['epoch'] = (
        pd.to_datetime(df['timestamp'], utc=True)
        .values.astype('datetime64[s]')
        .astype('int64')
    )
    df['bin_time'] = (df['epoch'] // BIN_SECONDS) * BIN_SECONDS
    df['dist_to_center'] = (df['epoch'] - (df['bin_time'] + BIN_SECONDS // 2)).abs()

    # One representative ping per (aircraft, bin) — the one nearest bin centre
    df = df.sort_values('dist_to_center')
    df = df.drop_duplicates(subset=['icao24', 'callsign', 'bin_time'], keep='first')

    df = df.sort_values(['icao24', 'callsign', 'bin_time'])
    df['deletion_time'] = df.groupby(['icao24', 'callsign'])['bin_time'].shift(-1)
    df['interval'] = df['deletion_time'] - df['bin_time']
    median_interval = df.groupby(['icao24', 'callsign'])['interval'].transform('median')
    df['deletion_time'] = df['deletion_time'].fillna(df['bin_time'] + median_interval)
    df['deletion_time'] = df['deletion_time'].fillna(df['bin_time'] + BIN_SECONDS)
    df['deletion_time'] = df['deletion_time'].astype('int64')
    df['extend_deg'] = df['noise_radius_m'] / 111_320

    all_points = []
    for row in tqdm(df.itertuples(index=False), total=len(df), desc="Processing flight data"):
        deletion_time = int(row.deletion_time)
        point = Point(
            name=f"{row.icao24}_{row.callsign}_{row.bin_time}",
            coordinates=[row.longitude, row.latitude],
            extend=float(row.extend_deg),
            insertion_time=int(row.bin_time),
            deletion_time=deletion_time,
        )
        point.extras['peak_noise_db'] = float(row.peak_noise_db)
        all_points.append(point)

    min_time = int(df['bin_time'].min())
    max_time = int(df['bin_time'].max())

    try:
        hr_tree_index = HRTreeIndex(node_capacity=12)
        hr_tree_index.bulk_load(all_points)
    except NotImplementedError:
        current_app.logger.warning("HR-Tree implementation is not available. Skipping HR-Tree indexing.")
        hr_tree_index = None

    try:
        mvrtree_index = MVRTreeIndex(capacity=12)
        mvrtree_index.bulk_load(all_points)
    except NotImplementedError:
        current_app.logger.warning("MVRTree implementation is not available. Skipping MVRTree indexing.")
        mvrtree_index = None

    try:
        rtree3d_index = RTree3DIndex(node_capacity=12)
        rtree3d_index.bulk_load(all_points)
    except NotImplementedError:
        current_app.logger.warning("RTree3D implementation is not available. Skipping RTree3D indexing.")
        rtree3d_index = None

    return hr_tree_index, mvrtree_index, rtree3d_index, all_points, min_time, max_time


@dataclass
class InMemoryData:
    apartments: list[Apartment]
    geometries: dict[str, SpatioTemporalObject]
    station_polygons: list[SpatioTemporalObject]
    embeddings: np.ndarray
    apartment_stats: ApartmentStatistics
    indexed_geometries: Optional[RTree]
    indexed_station_polygons: Optional[RTree]
    geometries_indexing_stats: Optional[IndexingStatistics]
    station_polygons_indexing_stats: Optional[IndexingStatistics]
    spatial_index_available: bool
    indexed_point_geometries: Optional[RTree]
    indexed_line_geometries: Optional[RTree]
    indexed_polygon_geometries: Optional[RTree]
    indexed_embeddings: dict[str, Optional[Union[
        LSH,
        RTreeVectorIndexReducedDimensionality,
        RTreeVectorIndexFullDimensionality]]]
    embedding_model: Optional[TextEmbedding]
    progress_trackers: dict[str, dict] = field(default_factory=dict)
    hr_tree_index: Optional[HRTreeIndex] = None
    mvrtree_index: Optional[MVRTreeIndex] = None
    rtree3d_index: Optional[RTree3DIndex] = None
    flight_points: Optional[list] = None
    flight_data_min_time: Optional[int] = None
    flight_data_max_time: Optional[int] = None

def _compute_apartment_statistics(apartments: list[Apartment]) -> ApartmentStatistics:
    point_count = 0
    polygon_count = 0
    polyline_count = 0

    for apartment in apartments:
        location_type = apartment.location_type.upper()
        if location_type == "POINT":
            point_count += 1
        elif location_type == "POLYGON":
            polygon_count += 1
        elif location_type == "POLYLINE":
            polyline_count += 1

    return ApartmentStatistics(
        total_apartments=len(apartments),
        point_count=point_count,
        polygon_count=polygon_count,
        polyline_count=polyline_count,
    )

def _build_data() -> InMemoryData:
    current_app.logger.debug("Current app: %s", current_app.name)
    current_app.logger.debug("CWD: %s", os.getcwd())

    current_app.logger.info("Loading data into memory")
    starting_time = time.time()
    geometries = load_geometries()
    end_time = time.time()
    current_app.logger.info(f"Geometries loaded in {end_time - starting_time:.2f} seconds")

    starting_time = time.time()
    apartments = load_apartments(geometries)
    end_time = time.time()
    current_app.logger.info(f"Apartments loaded in {end_time - starting_time:.2f} seconds")
    apartment_stats = _compute_apartment_statistics(apartments)

    starting_time = time.time()
    station_polygons = load_station_polygons()
    end_time = time.time()
    current_app.logger.warning(f"Station polygons loaded in {end_time - starting_time:.2f} seconds")
    current_app.logger.warning(f"Loaded {len(apartments)} apartments, {len(geometries)} geometries, and {len(station_polygons)} station polygons")
    
    starting_time = time.time()
    embeddings = load_embeddings(apartments)
    end_time = time.time()
    current_app.logger.info(f"Embeddings loaded in {end_time - starting_time:.2f} seconds")

    try:
        starting_time = time.time()
        indexed_geometries = RTree(node_capacity=12)
        indexed_geometries.bulk_load(list(geometries.values()))
        end_time = time.time()
        geometries_rtree_time = end_time - starting_time
        current_app.logger.warning(f"Geometries indexed in R-tree in {end_time - starting_time:.2f} seconds")
        all_geometries = list(geometries.values())
        point_geometries = [geo for geo in all_geometries if isinstance(geo, Point)]
        line_geometries = [geo for geo in all_geometries if isinstance(geo, LineString) or isinstance(geo, MultiLineString)]
        polygon_geometries = [geo for geo in all_geometries if isinstance(geo, Polygon) or isinstance(geo, MultiPolygon)]
        indexed_point_geometries = RTree(node_capacity=12)
        bulk_load_or_insert_rtree(indexed_point_geometries, point_geometries)
        indexed_line_geometries = RTree(node_capacity=12)
        bulk_load_or_insert_rtree(indexed_line_geometries, line_geometries)
        indexed_polygon_geometries = RTree(node_capacity=12)
        bulk_load_or_insert_rtree(indexed_polygon_geometries, polygon_geometries)
        starting_time = time.time()
        indexed_station_polygons = RTree(node_capacity=12)
        bulk_load_or_insert_rtree(indexed_station_polygons, station_polygons)
        end_time = time.time()
        station_polygons_rtree_time = end_time - starting_time

        current_app.logger.warning(f"Station polygons indexed in R-tree in {end_time - starting_time:.2f} seconds")

        geometries_indexing_stats = IndexingStatistics(total_items=len(geometries), indexing_time_seconds=geometries_rtree_time)
        station_polygons_indexing_stats = IndexingStatistics(total_items=len(station_polygons), indexing_time_seconds=station_polygons_rtree_time)

    except NotImplementedError:
        current_app.logger.warning("R-tree implementation is not available. Skipping spatial indexing.")
        indexed_geometries = None
        indexed_station_polygons = None

        geometries_indexing_stats = None
        station_polygons_indexing_stats = None

        indexed_point_geometries = None
        indexed_line_geometries = None
        indexed_polygon_geometries = None

    try:
        lsh_index = LSH(dimension=embeddings.shape[1])
        lsh_index.bulk_load(embeddings)
        current_app.logger.warning("LSH index created successfully.")
    except Exception as e:
        current_app.logger.warning("LSH indexing failed.")
        lsh_index = None

    try:
        rtree_vector_index_reduced = RTreeVectorIndexReducedDimensionality()
        rtree_vector_index_reduced.bulk_load(embeddings)
        current_app.logger.warning("R-tree vector index with reduced dimensionality created successfully.")
    except:
        current_app.logger.warning("R-tree vector index with reduced dimensionality failed.")
        rtree_vector_index_reduced = None

    try:
        rtree_vector_index_full = RTreeVectorIndexFullDimensionality()
        rtree_vector_index_full.bulk_load(embeddings)
        current_app.logger.warning("R-tree vector index with full dimensionality created successfully.")
    except:
        current_app.logger.warning("R-tree vector index with full dimensionality failed.")
        rtree_vector_index_full = None

    indexed_embeddings = {
        "LSH": lsh_index,
        "RTree PCA": rtree_vector_index_reduced,
        "RTree Full": rtree_vector_index_full
    }

    try:
        hr_tree_index, mvrtree_index, rtree3d_index, flight_points, flight_data_min_time, flight_data_max_time = load_spatio_temporal_data()
        current_app.logger.warning("Spatiotemporal indices (HR-Tree, MVR-Tree, R-Tree 3D) created successfully.")
    except Exception as e:
        current_app.logger.warning(f"Spatiotemporal indexing failed: {e}")
        hr_tree_index = None
        mvrtree_index = None
        rtree3d_index = None
        flight_points = None
        flight_data_min_time = None
        flight_data_max_time = None

    return InMemoryData(
        apartments=apartments,
        geometries=geometries,
        station_polygons=station_polygons,
        embeddings=embeddings,
        apartment_stats=apartment_stats,
        spatial_index_available=indexed_geometries is not None and indexed_station_polygons is not None,
        indexed_geometries=indexed_geometries,
        indexed_station_polygons=indexed_station_polygons,
        geometries_indexing_stats=geometries_indexing_stats,
        station_polygons_indexing_stats=station_polygons_indexing_stats,
        indexed_point_geometries=indexed_point_geometries,
        indexed_line_geometries=indexed_line_geometries,
        indexed_polygon_geometries=indexed_polygon_geometries,
        indexed_embeddings=indexed_embeddings,
        embedding_model=get_embedding_model(),
        hr_tree_index=hr_tree_index,
        mvrtree_index=mvrtree_index,
        rtree3d_index=rtree3d_index,
        flight_points=flight_points,
        flight_data_min_time=flight_data_min_time,
        flight_data_max_time=flight_data_max_time,
    )


@lru_cache(maxsize=1)
def _get_cached_data() -> InMemoryData:
    return _build_data()


def get_data() -> InMemoryData:
    return _get_cached_data()
