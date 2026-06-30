import { AppActionType } from './reducer.js';

export const createApartmentsWorkflow = (deps) => {
    const {
        store,
        getState,
        apiClient,
        mapManager,
        getSelectedStationIds,
        mapApartmentsToGeojson,
        onApartmentsGeojson
    } = deps;

    let trackerPollingIntervalId = null;
    let apartmentsAbortController = null;

    const createTrackerId = () => {
        if (window.crypto?.randomUUID) {
            return window.crypto.randomUUID();
        }

        return `tracker-${Date.now()}-${Math.random().toString(16).slice(2)}`;
    };

    const hideTrackerProgressPanel = () => {
        store.dispatch({ type: AppActionType.SET_TRACKER_VISIBLE, payload: false });
        store.dispatch({ type: AppActionType.SET_TRACKER_PROGRESS, payload: null });
    };

    const stopTrackerPolling = () => {
        if (trackerPollingIntervalId) {
            clearInterval(trackerPollingIntervalId);
        }

        trackerPollingIntervalId = null;
        store.dispatch({ type: AppActionType.SET_TRACKER_POLLING_IN_FLIGHT, payload: false });
    };

    const fetchTrackerProgress = async (trackerId) => {
        return await apiClient.fetchTrackerProgress(trackerId);
    };

    const startTrackerPolling = async (trackerId, requestSequence) => {
        const pollOnce = async () => {
            if (
                requestSequence !== getState().requests.apartmentsRequestSequence
                || getState().requests.trackerPollingInFlight
            ) {
                return;
            }

            store.dispatch({ type: AppActionType.SET_TRACKER_POLLING_IN_FLIGHT, payload: true });
            const progressPayload = await fetchTrackerProgress(trackerId);
            store.dispatch({ type: AppActionType.SET_TRACKER_POLLING_IN_FLIGHT, payload: false });

            if (requestSequence !== getState().requests.apartmentsRequestSequence) {
                return;
            }

            if (progressPayload) {
                store.dispatch({ type: AppActionType.SET_TRACKER_PROGRESS, payload: progressPayload });
            }
        };

        store.dispatch({ type: AppActionType.SET_TRACKER_VISIBLE, payload: true });
        store.dispatch({ type: AppActionType.SET_TRACKER_PROGRESS, payload: null });
        await pollOnce();
        trackerPollingIntervalId = setInterval(pollOnce, 180);
    };

    const updateApartments = async (withBBoxLimits) => {
        store.dispatch({ type: AppActionType.INCREMENT_APARTMENTS_REQUEST_SEQUENCE });
        const requestSequence = getState().requests.apartmentsRequestSequence;
        store.dispatch({ type: AppActionType.SET_LOADING_MESSAGE, payload: 'Loading apartments...' });
        stopTrackerPolling();

        const filters = getState().filters;
        const useBBoxLimits = typeof withBBoxLimits === 'boolean' ? withBBoxLimits : filters.spatialFilterEnabled;
        const bounds = mapManager.getBoundsArray();

        if (useBBoxLimits) {
            mapManager.updateLatestBoundsRectangle(bounds);
        }
        mapManager.setLatestBoundsVisibility(useBBoxLimits);

        const stationIds = filters.filterByStationPolygons ? getSelectedStationIds() : null;
        const shouldTrackProgress = useBBoxLimits || (Array.isArray(stationIds) && stationIds.length > 0);
        const trackerId = shouldTrackProgress ? createTrackerId() : null;

        if (trackerId) {
            await startTrackerPolling(trackerId, requestSequence);
        } else {
            hideTrackerProgressPanel();
        }

        if (apartmentsAbortController) {
            apartmentsAbortController.abort();
        }

        const currentAbortController = new AbortController();
        apartmentsAbortController = currentAbortController;

        let apartments;
        try {
            apartments = await apiClient.fetchApartments({
                bounds,
                withBBoxLimits: useBBoxLimits,
                stationIds,
                withSpatialIndex: filters.spatialIndexEnabled,
                trackerId,
                signal: currentAbortController.signal
            });
        } finally {
            if (apartmentsAbortController === currentAbortController) {
                apartmentsAbortController = null;
            }
        }

        if (apartments?.aborted) {
            return;
        }

        if (requestSequence !== getState().requests.apartmentsRequestSequence) {
            return;
        }

        stopTrackerPolling();

        if (trackerId) {
            const finalProgress = await fetchTrackerProgress(trackerId);
            if (finalProgress) {
                store.dispatch({ type: AppActionType.SET_TRACKER_PROGRESS, payload: finalProgress });
            }
        }

        store.dispatch({
            type: AppActionType.SET_APARTMENTS_STATS,
            payload: {
                count: apartments.count,
                queryTimeMs: apartments.query_time
            }
        });

        const geojson = mapApartmentsToGeojson(apartments.apartments);
        onApartmentsGeojson(geojson);
        store.dispatch({ type: AppActionType.SET_LOADING_MESSAGE, payload: 'Loading complete.' });
    };

    return {
        updateApartments
    };
};
