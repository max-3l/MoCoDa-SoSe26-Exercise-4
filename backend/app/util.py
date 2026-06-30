import json

def parse_station_ids_from_request(request):
    station_ids_raw = request.args.get('station_ids')
    if not station_ids_raw:
        return None

    try:
        station_ids = json.loads(station_ids_raw)
        if isinstance(station_ids, list) and all(isinstance(station_id, str) for station_id in station_ids):
            return station_ids
        else:
            raise ValueError("Invalid format for 'station_ids'. Expected a JSON array of strings.")
    except json.JSONDecodeError:
        raise ValueError("Invalid JSON format for 'station_ids'.")

def parse_polygons_from_request(request):
    polygons_raw = request.args.get('polygons')
    if not polygons_raw:
        return None

    def is_coordinate_pair(value):
        return isinstance(value, list) and len(value) == 2 and all(isinstance(coord, (int, float)) for coord in value)

    def normalize_ring(coordinates):
        ring = [[coordinate[0], coordinate[1]] for coordinate in coordinates]
        if ring and ring[0] != ring[-1]:
            ring.append(ring[0])
        return ring

    def is_polygon(value):
        return isinstance(value, list) and len(value) >= 3 and all(is_coordinate_pair(coordinate) for coordinate in value)

    def is_bounds(value):
        return isinstance(value, list) and len(value) == 2 and all(is_coordinate_pair(bound) for bound in value)

    try:
        polygons = json.loads(polygons_raw)

        if is_bounds(polygons):
            south_west, north_east = polygons
            return [[
                [south_west[0], south_west[1]],
                [north_east[0], south_west[1]],
                [north_east[0], north_east[1]],
                [south_west[0], north_east[1]],
                [south_west[0], south_west[1]],
            ]]

        if is_polygon(polygons):
            return [normalize_ring(polygons)]

        if isinstance(polygons, list) and all(is_polygon(polygon) for polygon in polygons):
            return [normalize_ring(polygon) for polygon in polygons]

        raise ValueError("Invalid format for 'polygons'. Expected bounds [[[x1, y1], [x2, y2]]] or polygons [[[x1, y1], ...], ...].")
    except json.JSONDecodeError:
        raise ValueError("Invalid JSON format for 'polygons'.")
