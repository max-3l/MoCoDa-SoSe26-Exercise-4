export const AppActionType = {
    TOGGLE_SPATIAL_FILTER: 'TOGGLE_SPATIAL_FILTER',
    TOGGLE_SPATIAL_INDEX_USAGE: 'TOGGLE_SPATIAL_INDEX_USAGE',
    TOGGLE_STATION_POLYGONS_VISIBILITY: 'TOGGLE_STATION_POLYGONS_VISIBILITY',
    TOGGLE_STATION_FILTER: 'TOGGLE_STATION_FILTER',
    TOGGLE_STREET_STATISTICS_VISIBILITY: 'TOGGLE_STREET_STATISTICS_VISIBILITY',
    INCREMENT_APARTMENTS_REQUEST_SEQUENCE: 'INCREMENT_APARTMENTS_REQUEST_SEQUENCE',
    SET_TRACKER_POLLING_IN_FLIGHT: 'SET_TRACKER_POLLING_IN_FLIGHT',
    SET_LOADING_MESSAGE: 'SET_LOADING_MESSAGE',
    SET_APARTMENTS_STATS: 'SET_APARTMENTS_STATS',
    SET_TRACKER_PROGRESS: 'SET_TRACKER_PROGRESS',
    SET_TRACKER_VISIBLE: 'SET_TRACKER_VISIBLE',
    SET_FEATURE_AVAILABILITY: 'SET_FEATURE_AVAILABILITY',
    SET_SELECTED_STATION_IDS: 'SET_SELECTED_STATION_IDS',
    REFRESH_APARTMENTS: 'REFRESH_APARTMENTS',
    STATION_SELECTION_CHANGED: 'STATION_SELECTION_CHANGED',
    TOGGLE_APARTMENTS_VISIBILITY: 'TOGGLE_APARTMENTS_VISIBILITY'
};

export const initialAppState = {
    filters: {
        spatialFilterEnabled: false,
        spatialIndexEnabled: false,
        showStationPolygons: true,
        filterByStationPolygons: false,
        showStreetStatistics: false,
        showApartments: true
    },
    requests: {
        apartmentsRequestSequence: 0,
        trackerPollingInFlight: false
    },
    ui: {
        apartmentCount: 0,
        queryTimeMs: 0,
        loadingMessage: 'Loading apartments...',
        trackerProgress: null,
        trackerVisible: false
    },
    capabilities: {
        spatialIndexQueryAvailable: true,
        streetStatisticsAvailable: true
    },
    stations: {
        selectedStationIds: []
    }
};

const withFilter = (state, key, value) => ({
    ...state,
    filters: {
        ...state.filters,
        [key]: value
    }
});

export const reduceAppState = (state, action) => {
    switch (action.type) {
        case AppActionType.TOGGLE_SPATIAL_FILTER:
            return withFilter(state, 'spatialFilterEnabled', !state.filters.spatialFilterEnabled);
        case AppActionType.TOGGLE_SPATIAL_INDEX_USAGE:
            return withFilter(state, 'spatialIndexEnabled', !state.filters.spatialIndexEnabled);
        case AppActionType.TOGGLE_STATION_POLYGONS_VISIBILITY:
            return withFilter(state, 'showStationPolygons', !state.filters.showStationPolygons);
        case AppActionType.TOGGLE_STATION_FILTER:
            return withFilter(state, 'filterByStationPolygons', !state.filters.filterByStationPolygons);
        case AppActionType.TOGGLE_STREET_STATISTICS_VISIBILITY:
            return withFilter(state, 'showStreetStatistics', !state.filters.showStreetStatistics);
        case AppActionType.TOGGLE_APARTMENTS_VISIBILITY:
            return withFilter(state, 'showApartments', !state.filters.showApartments);
        case AppActionType.INCREMENT_APARTMENTS_REQUEST_SEQUENCE:
            return {
                ...state,
                requests: {
                    ...state.requests,
                    apartmentsRequestSequence: state.requests.apartmentsRequestSequence + 1
                }
            };
        case AppActionType.SET_TRACKER_POLLING_IN_FLIGHT:
            return {
                ...state,
                requests: {
                    ...state.requests,
                    trackerPollingInFlight: Boolean(action.payload)
                }
            };
        case AppActionType.SET_LOADING_MESSAGE:
            return {
                ...state,
                ui: {
                    ...state.ui,
                    loadingMessage: String(action.payload ?? '')
                }
            };
        case AppActionType.SET_APARTMENTS_STATS: {
            const payload = action.payload ?? {};
            return {
                ...state,
                ui: {
                    ...state.ui,
                    apartmentCount: Number(payload.count ?? 0),
                    queryTimeMs: Number(payload.queryTimeMs ?? 0)
                }
            };
        }
        case AppActionType.SET_TRACKER_PROGRESS:
            return {
                ...state,
                ui: {
                    ...state.ui,
                    trackerProgress: action.payload ?? null
                }
            };
        case AppActionType.SET_TRACKER_VISIBLE:
            return {
                ...state,
                ui: {
                    ...state.ui,
                    trackerVisible: Boolean(action.payload)
                }
            };
        case AppActionType.SET_FEATURE_AVAILABILITY: {
            const payload = action.payload ?? {};
            const capabilities = {
                ...state.capabilities,
                ...(Object.prototype.hasOwnProperty.call(payload, 'spatialIndexQueryAvailable')
                    ? { spatialIndexQueryAvailable: Boolean(payload.spatialIndexQueryAvailable) }
                    : {}),
                ...(Object.prototype.hasOwnProperty.call(payload, 'streetStatisticsAvailable')
                    ? { streetStatisticsAvailable: Boolean(payload.streetStatisticsAvailable) }
                    : {})
            };

            return {
                ...state,
                capabilities,
                filters: {
                    ...state.filters,
                    spatialIndexEnabled: capabilities.spatialIndexQueryAvailable ? state.filters.spatialIndexEnabled : false,
                    showStreetStatistics: capabilities.streetStatisticsAvailable ? state.filters.showStreetStatistics : false
                }
            };
        }
        case AppActionType.SET_SELECTED_STATION_IDS:
            return {
                ...state,
                stations: {
                    ...state.stations,
                    selectedStationIds: Array.isArray(action.payload) ? action.payload : []
                }
            };
        default:
            return state;
    }
};
