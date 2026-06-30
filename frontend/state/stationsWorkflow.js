import { isFeatureCollection } from './geojsonUtils.js';

export const createStationsWorkflow = (deps) => {
    const {
        getState,
        apiClient,
        mapManager,
        getSelectedStationIds
    } = deps;

    const setStationPolygonsVisibility = (visible) => {
        mapManager.setStationPolygonsVisibility(visible);
    };

    const filterStationPolygonsBySelection = (stationPolygonsGeoJson) => {
        if (!isFeatureCollection(stationPolygonsGeoJson)) {
            return {
                type: 'FeatureCollection',
                features: []
            };
        }

        const selectedStationIds = new Set(getSelectedStationIds());
        return {
            type: 'FeatureCollection',
            features: stationPolygonsGeoJson.features.filter((feature) => selectedStationIds.has(feature?.properties?.name))
        };
    };

    const updateStationPolygonsOnMap = async () => {
        const stationPolygonsPayload = await apiClient.fetchStationPolygons();
        const filteredStationPolygons = filterStationPolygonsBySelection(stationPolygonsPayload.station_polygons);

        mapManager.updateStationPolygons(filteredStationPolygons);
        setStationPolygonsVisibility(getState().filters.showStationPolygons);
    };

    const fetchStationNames = async () => {
        return await apiClient.fetchStationNames();
    };

    return {
        setStationPolygonsVisibility,
        updateStationPolygonsOnMap,
        fetchStationNames
    };
};
