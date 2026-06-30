import { AppActionType } from '../state/reducer.js';

export const createControlsBinder = (deps) => {
    const {
        dispatch,
        onEnableAllStations,
        onEnableNoStations,
        onStationSelectionChanged
    } = deps;

    const bindControls = () => {
        document.getElementById('update-apartments')?.addEventListener('click', () => {
            dispatch({ type: AppActionType.REFRESH_APARTMENTS });
        });

        document.getElementById('toggle-spatial-index-btn')?.addEventListener('click', () => {
            dispatch({ type: AppActionType.TOGGLE_SPATIAL_FILTER });
        });

        document.getElementById('toggle-spatial-index-query-btn')?.addEventListener('click', () => {
            dispatch({ type: AppActionType.TOGGLE_SPATIAL_INDEX_USAGE });
        });

        document.getElementById('toggle-apartments-btn')?.addEventListener('click', () => {
            dispatch({ type: AppActionType.TOGGLE_APARTMENTS_VISIBILITY });
        });

        document.getElementById('toggle-station-btn')?.addEventListener('click', () => {
            dispatch({ type: AppActionType.TOGGLE_STATION_POLYGONS_VISIBILITY });
        });

        document.getElementById('toggle-station-filter-btn')?.addEventListener('click', () => {
            dispatch({ type: AppActionType.TOGGLE_STATION_FILTER });
        });

        document.getElementById('toggle-street-statistics-btn')?.addEventListener('click', () => {
            dispatch({ type: AppActionType.TOGGLE_STREET_STATISTICS_VISIBILITY });
        });

        document.getElementById('all-stations')?.addEventListener('click', () => {
            onEnableAllStations();
            onStationSelectionChanged();
        });

        document.getElementById('no-stations')?.addEventListener('click', () => {
            onEnableNoStations();
            onStationSelectionChanged();
        });
    };

    return {
        bindControls
    };
};
