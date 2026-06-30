import { AppActionType } from './reducer.js';

export const registerAppEffects = (effects, deps) => {
    const {
        store,
        updateApartments,
        setStationPolygonsVisibility,
        updateStreetStatisticsOnMap,
        setStreetStatisticsVisibility,
        updateStationPolygonsOnMap,
        setApartmentsVisibility
    } = deps;

    effects.register(AppActionType.TOGGLE_SPATIAL_FILTER, async ({ nextState }) => {
        await updateApartments(nextState.filters.spatialFilterEnabled);
    });

    effects.register(AppActionType.TOGGLE_SPATIAL_INDEX_USAGE, async () => {
        await updateApartments();
    });

    effects.register(AppActionType.TOGGLE_APARTMENTS_VISIBILITY, ({ nextState }) => {
        setApartmentsVisibility(nextState.filters.showApartments);
    });

    effects.register(AppActionType.TOGGLE_STATION_POLYGONS_VISIBILITY, ({ nextState }) => {
        setStationPolygonsVisibility(nextState.filters.showStationPolygons);
    });

    effects.register(AppActionType.TOGGLE_STREET_STATISTICS_VISIBILITY, async ({ nextState }) => {
        if (nextState.filters.showStreetStatistics) {
            store.dispatch({ type: AppActionType.SET_LOADING_MESSAGE, payload: 'Loading street statistics...' });
            await updateStreetStatisticsOnMap();
            store.dispatch({ type: AppActionType.SET_LOADING_MESSAGE, payload: 'Loading complete.' });
            return;
        }

        setStreetStatisticsVisibility(false);
    });

    effects.register(AppActionType.REFRESH_APARTMENTS, async () => {
        await updateApartments();
    });

    effects.register(AppActionType.STATION_SELECTION_CHANGED, async ({ nextState }) => {
        await updateStationPolygonsOnMap();

        if (nextState.filters.filterByStationPolygons) {
            await updateApartments();
        }
    });
};
