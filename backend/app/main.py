from backend.data.ndShapes import NDPoint
from backend.data.ndShapes import BoundingBox
from backend.data.ndShapes import IndexableSpatialObject
import os
from dataclasses import asdict, is_dataclass

from flask import Flask, send_from_directory
from backend.data.data import get_data, Apartment, POI

from backend.app.util import parse_polygons_from_request, parse_station_ids_from_request

from werkzeug.local import LocalProxy
from flask import request
from backend.filter.spatial.filter import indexed_multiple_objects_intersection_filter, multiple_objects_intersection_filter

from backend.data.models import Polygon, SpatioTemporalObject, MBR
from flask_cors import CORS
from flask_compress import Compress
import time
from flask.json.provider import DefaultJSONProvider
import numpy as np
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry

from backend.filter.spatial.join import indexed_spatial_join
from backend.queries.spatiotemporal.queries import BIN_SECONDS, default_timestep


class CustomJSONProvider(DefaultJSONProvider):
    def default(self, obj):
        if isinstance(obj, Apartment):
            return obj.to_json_dict()
        if isinstance(obj, SpatioTemporalObject):
            return obj.to_geojson_feature()
        if isinstance(obj, (BoundingBox, NDPoint)):
            return obj.to_json_dict()
        if isinstance(obj, BaseGeometry):
            return mapping(obj)
        if isinstance(obj, POI):
            return asdict(obj)
        if is_dataclass(obj):
            return asdict(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, set):
            return list(obj)
        return super().default(obj)


frontend_dist = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../frontend')
app = Flask(__name__, static_folder=frontend_dist, static_url_path='/')
app.json_provider_class = CustomJSONProvider
app.json = app.json_provider_class(app)
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0
CORS(app)
Compress(app)

data = LocalProxy(get_data)

@app.after_request
def disable_response_cache(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

@app.route("/")
def hello_world():
    return "<a href='/status'>Check Status</a><br><a href='/apartments'>Get Apartments</a><br><a href='/map'>View Map</a>"

@app.route("/status")
def get_status():
    has_flight_data = data.flight_data_min_time is not None and data.flight_data_max_time is not None
    flight_default_timestep = (
        default_timestep(data.flight_data_min_time, data.flight_data_max_time) if has_flight_data else None
    )
    flight_default_interval_start, flight_default_interval_end = (
        (data.flight_data_min_time, data.flight_data_max_time) if has_flight_data else (None, None)
    )

    return {
        "status": "running",
        "spatial_index_available": data.spatial_index_available,
        "apartments_loaded": len(data.apartments),
        "geometries_loaded": len(data.geometries),
        "station_polygons_loaded": len(data.station_polygons),
        "rtree_indexed_geometries": data.indexed_geometries is not None,
        "rtree_indexed_station_polygons": data.indexed_station_polygons is not None,
        "apartment_statistics": {
            "total_apartments": data.apartment_stats.total_apartments,
            "point_count": data.apartment_stats.point_count,
            "polygon_count": data.apartment_stats.polygon_count,
            "polyline_count": data.apartment_stats.polyline_count,
        },
        "geometries_rtree_statistics": {
            "total_indexed_geometries": data.geometries_indexing_stats.total_items,
            "indexing_time_seconds": data.geometries_indexing_stats.indexing_time_seconds
        } if data.geometries_indexing_stats is not None else None,
        "station_polygons_rtree_statistics": {
            "total_indexed_station_polygons": data.station_polygons_indexing_stats.total_items,
            "indexing_time_seconds": data.station_polygons_indexing_stats.indexing_time_seconds
        } if data.station_polygons_indexing_stats is not None else None,
        "street_statistics_index_available": (
            data.indexed_point_geometries is not None and data.indexed_line_geometries is not None
        ),
        "indexed_embeddings": {
                "LSH": data.indexed_embeddings.get("LSH") is not None,
                "RTree PCA": data.indexed_embeddings.get("RTree PCA") is not None,
                "RTree Full": data.indexed_embeddings.get("RTree Full") is not None,
        },
        "hr_tree_index_available": data.hr_tree_index is not None,
        "mvrtree_index_available": data.mvrtree_index is not None,
        "rtree3d_index_available": data.rtree3d_index is not None,
        "flight_data_min_time": data.flight_data_min_time,
        "flight_data_max_time": data.flight_data_max_time,
        "flight_default_timestep": flight_default_timestep,
        "flight_default_interval_start": flight_default_interval_start,
        "flight_default_interval_end": flight_default_interval_end,
        "flight_bin_seconds": BIN_SECONDS,
    }

@app.route("/apartments")
def get_apartments():
    start_time = time.time()
    polygons = parse_polygons_from_request(request)
    station_ids = parse_station_ids_from_request(request)
    tracker_id = request.args.get('tracker_id', None)
    spatial_index_arg = request.args.get('spatial_index', 'false').strip().lower()
    use_spatial_index = spatial_index_arg in {'1', 'true', 'yes', 'on'}
    apartments = data.apartments

    query_polygons = []

    if polygons is not None:
        query_polygons.extend([Polygon("", polygon) for polygon in polygons])

    if station_ids is not None:
        query_polygons.extend([polygon for polygon in data.station_polygons if polygon.name in station_ids])

    if len(query_polygons) > 0:
        if data.indexed_geometries is not None and use_spatial_index:
            # Use R-tree index for efficient querying
            index = data.indexed_geometries
            found_geometries = indexed_multiple_objects_intersection_filter(query_polygons, index, tracker_id=tracker_id)
            apartments_set = set()
            for geo in found_geometries:
                apartments_set.update(geo.extras.get('apartments', []))
            apartments = list(apartments_set)
        else:
            # Fall back to brute-force filtering if no index is available or requested
            apartments = multiple_objects_intersection_filter(query_polygons, apartments, tracker_id=tracker_id)

    end_time = time.time()
    query_time = (end_time - start_time) * 1000

    return {
        "count": len(apartments),
        "apartments": apartments,
        "query_time": query_time,
    }

@app.route("/apartments/<apartment_id>/geometry")
def get_apartment_geometry(apartment_id):
    apartment = next((item for item in data.apartments if item.id == apartment_id), None)

    if apartment is None:
        return {"error": f"Apartment '{apartment_id}' not found."}, 404

    if apartment.geometry is None:
        return {"error": f"Apartment '{apartment_id}' has no geometry."}, 404

    return {
        "apartment_id": apartment.id,
        "geometry_id": apartment.poi.geometry_id,
        "geometry": apartment.geometry,
    }

@app.route("/geometries")
def get_geometries():
    start_time = time.time()
    polygons = parse_polygons_from_request(request)
    geometries = list(data.geometries.values())

    if polygons is not None:
        pgs = [Polygon("", polygon) for polygon in polygons]
        geometries = multiple_objects_intersection_filter(pgs, geometries)

    end_time = time.time()
    query_time = (end_time - start_time) * 1000

    return {
        "count": len(geometries),
        "geometries": {
            "type": "FeatureCollection",
            "features": geometries,
        },
        "query_time": query_time,
    }

@app.route("/station_polygons")
def get_station_polygons():
    start_time = time.time()
    polygons = parse_polygons_from_request(request)
    station_polygons = data.station_polygons

    if polygons is not None:
        pgs = [Polygon("", polygon) for polygon in polygons]
        station_polygons = multiple_objects_intersection_filter(pgs, station_polygons)

    end_time = time.time()
    query_time = (end_time - start_time) * 1000

    return {
        "count": len(station_polygons),
        "station_polygons": {
            "type": "FeatureCollection",
            "features": station_polygons,
        },
        "query_time": query_time,
    }

@app.route("/station-names")
def get_station_names():
    station_names = [polygon.name for polygon in data.station_polygons]
    return {"station_names": station_names}

@app.route("/street-statistics")
def get_street_statistics():
    if not data.indexed_point_geometries or not data.indexed_line_geometries:
        return { 'error': 'RTree is not implemented' }, 500
    
    start_time = time.time()
    pairs = indexed_spatial_join(data.indexed_line_geometries, data.indexed_point_geometries)
    duration = (time.time() - start_time) * 1000
    print(f"Indexed spatial join completed in {duration:.2f} ms with {len(pairs)} intersecting pairs found.")
    counts = {}
    for a, _ in pairs:
        count = counts.get(a.name, { "geo": a, "count": 0 })
        count['count'] += 1
        counts[a.name] = count

    all_geometries = []
    for count_dict in counts.values():
        geometry = count_dict["geo"].to_geojson_geometry()
        all_geometries.append({
            "type": "Feature",
            "geometry": geometry,
            "properties": {
                "name": count_dict["geo"].name,
                "count": count_dict["count"]
            }
        })
    print(f"Street statistics query completed in {duration:.2f} ms with {len(all_geometries)} geometries.")
    return {
        "query_time": duration,
        "street_polygons": {
            "type": "FeatureCollection",
            "features": all_geometries
        }
    }

@app.route("/map")
def get_map():
    return send_from_directory(frontend_dist, "index.html")

@app.route("/progress/<tracker_id>")
def get_progress(tracker_id):
    tracker = data.progress_trackers.get(tracker_id)
    if tracker is None:
        return {"error": f"Progress tracker with ID '{tracker_id}' not found."}, 404

    return {
        "tracker_id": tracker_id,
        "progress": tracker, 
    }

@app.route("/query-text")
def query_text():
    query = request.args.get('query', '').strip()
    if not query:
        return {"error": "Query parameter is required."}, 400
    
    # Embed the query
    embedded_query = next(iter(data.embedding_model.embed([query])))
    embedded_query = embedded_query / np.linalg.norm(embedded_query)
    index_result = {}

    start_time = time.time()
    gt_sims = [embedded_query @ el.T for el in data.embeddings]
    gt_index = np.argmax(gt_sims)
    gt_sim = gt_sims[gt_index]
    end_time = time.time()
    query_time = (end_time - start_time) * 1000

    index_result["Ground Truth - Brute Force"] = {
        "query_time": query_time,
        "message": "Ground truth similarity computed using brute-force dot product.",
        "most_similar_index": int(gt_index),
        "similarity": float(gt_sim),
        "apartment_result": data.apartments[int(gt_index)]
    }

    for index_name, index in data.indexed_embeddings.items():
        if index is not None:
            start_time = time.time()
            max_id = index.query(embedded_query)
            max_id = int(max_id)
            max_sim = float(embedded_query @ data.embeddings[max_id])
            end_time = time.time()
            query_time = (end_time - start_time) * 1000
            index_result[index_name] = {
                "query_time": query_time,
                "message": f"Queried {index_name} for approximate nearest neighbors.",
                "most_similar_index": max_id,
                "similarity": float(max_sim),
                "apartment_result": data.apartments[max_id]
            }
        else:
            print(f"{index_name} is not available for querying.")
    return index_result

# ---------------------------------------------------------------------------
# Noise query helpers
# ---------------------------------------------------------------------------

def _run_index_queries(index, geometry, timestep, start_time, end_time):
    from backend.queries.spatiotemporal.queries import (
        noise_at_apartment_timestep,
        noise_at_apartment_interval,
        noise_city_interval,
        noise_city_timestep,
    )
    t0 = time.time(); q1 = noise_at_apartment_timestep(index, geometry, timestep); t1 = time.time()
    t2 = time.time(); q2 = noise_at_apartment_interval(index, geometry, start_time, end_time); t3 = time.time()
    t4 = time.time(); q3 = noise_city_timestep(index, timestep); t5 = time.time()
    t6 = time.time(); q4 = noise_city_interval(index, start_time, end_time); t7 = time.time()
    return {
        "q1_noise_db": q1, "q1_time_ms": (t1 - t0) * 1000,
        "q2_noise_db": q2, "q2_time_ms": (t3 - t2) * 1000,
        "q3_noise_db": q3, "q3_time_ms": (t5 - t4) * 1000,
        "q4_noise_db": q4, "q4_time_ms": (t7 - t6) * 1000,
    }

def _run_naive_queries(all_points, geometry, timestep, start_time, end_time):
    from backend.queries.spatiotemporal.queries import avg_noise

    def alive_at(timestep, points):
        return [p for p in points
                if p.insertion_time <= timestep and (p.deletion_time is None or p.deletion_time > timestep)]

    def alive_in(start, end, points):
        return [p for p in points
                if p.insertion_time <= end and (p.deletion_time is None or p.deletion_time > start)]

    t0 = time.time(); q1 = avg_noise(alive_at(timestep, filter(geometry.intersects, all_points))); t1 = time.time()
    t2 = time.time(); q2 = avg_noise(alive_in(start_time, end_time, filter(geometry.intersects, all_points))); t3 = time.time()
    t4 = time.time(); q3 = avg_noise(alive_at(timestep, all_points)); t5 = time.time()
    t6 = time.time(); q4 = avg_noise(alive_in(start_time, end_time, all_points)); t7 = time.time()
    return {
        "q1_noise_db": q1, "q1_time_ms": (t1 - t0) * 1000,
        "q2_noise_db": q2, "q2_time_ms": (t3 - t2) * 1000,
        "q3_noise_db": q3, "q3_time_ms": (t5 - t4) * 1000,
        "q4_noise_db": q4, "q4_time_ms": (t7 - t6) * 1000,
    }


# Registry of noise index runners.
# To add a new index implementation, add an entry here:
#   "My Index Name": lambda: _run_index_queries(my_index, geometry, timestep, start_time, end_time)
def _build_noise_runners(geometry, timestep, start_time, end_time):
    runners = {}
    if data.hr_tree_index is not None:
        runners["HR-Tree"] = lambda: _run_index_queries(
            data.hr_tree_index, geometry, timestep, start_time, end_time)
    if data.mvrtree_index is not None:
        runners["MVR-Tree (libspatialindex)"] = lambda: _run_index_queries(
            data.mvrtree_index, geometry, timestep, start_time, end_time)
    if data.rtree3d_index is not None:
        runners["R-Tree (time as 3rd dim)"] = lambda: _run_index_queries(
            data.rtree3d_index, geometry, timestep, start_time, end_time)
    if data.flight_points is not None:
        runners["Naive Brute Force"] = lambda: _run_naive_queries(
            data.flight_points, geometry, timestep, start_time, end_time)
    return runners


@app.route("/apartments/<apartment_id>/noise-query")
def get_apartment_noise_query(apartment_id):
    apartment = next((a for a in data.apartments if a.id == apartment_id), None)
    if apartment is None:
        return {"error": f"Apartment '{apartment_id}' not found."}, 404
    if apartment.geometry is None:
        return {"error": f"Apartment '{apartment_id}' has no geometry."}, 404

    if data.flight_data_min_time is None or data.flight_data_max_time is None:
        return {"error": "No flight data is available."}, 503

    default_week_start, default_week_end = (data.flight_data_min_time, data.flight_data_max_time)

    try:
        timestep   = int(request.args.get('timestep',   default_timestep(data.flight_data_min_time, data.flight_data_max_time)))
        start_time = int(request.args.get('start_time', default_week_start))
        end_time   = int(request.args.get('end_time',   default_week_end))
    except (ValueError, TypeError) as exc:
        return {"error": f"Invalid time parameters: {exc}"}, 400

    runners = _build_noise_runners(apartment.geometry, timestep, start_time, end_time)
    if not runners:
        return {"error": "No noise index is available."}, 503

    results = {name: runner() for name, runner in runners.items()}
    return results


if __name__ == '__main__':
    app.run(debug=True, port=5001)
