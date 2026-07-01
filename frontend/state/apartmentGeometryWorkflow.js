import { AppActionType } from './reducer.js';

export const createApartmentGeometryWorkflow = (deps) => {
    const {
        store,
        apiClient,
        mapManager,
        onApartmentSelected,
    } = deps;

    const onApartmentPointClick = async (event) => {
        const clickedFeature = event.features?.[0];
        const apartmentId = clickedFeature?.properties?.id;

        if (!apartmentId) {
            return;
        }

        store.dispatch({
            type: AppActionType.SET_LOADING_MESSAGE,
            payload: `Loading geometry for apartment ${apartmentId}...`
        });

        const exactGeometry = await apiClient.fetchExactGeometryForApartment(apartmentId);

        if (!exactGeometry) {
            store.dispatch({
                type: AppActionType.SET_LOADING_MESSAGE,
                payload: 'Could not load exact geometry.'
            });
            return;
        }

        mapManager.highlightExactGeometry(exactGeometry);
        store.dispatch({
            type: AppActionType.SET_LOADING_MESSAGE,
            payload: `Highlighted exact geometry for apartment ${apartmentId}.`
        });

        onApartmentSelected?.({ id: apartmentId });
    };

    return {
        onApartmentPointClick
    };
};
