import { AppActionType } from '../state/reducer.js';

export const createStationListController = (deps) => {
    const {
        store,
        loadingStationsPlaceholder,
        fetchStationNames,
        onStationSelectionChanged
    } = deps;

    const getStationListElement = () => {
        return document.getElementById('station-list-items');
    };

    const syncSelectedStationIdsFromDom = () => {
        const stationList = getStationListElement();
        if (!stationList) {
            store.dispatch({ type: AppActionType.SET_SELECTED_STATION_IDS, payload: [] });
            return [];
        }

        const selectedStationButtons = stationList.querySelectorAll('input[type="checkbox"]:checked');
        const selectedIds = Array.from(selectedStationButtons).map((button) => button.value);
        store.dispatch({ type: AppActionType.SET_SELECTED_STATION_IDS, payload: selectedIds });
        return selectedIds;
    };

    const enableAllStations = () => {
        const stationList = getStationListElement();
        const stationButtons = stationList?.querySelectorAll('input[type="checkbox"]') ?? [];
        stationButtons.forEach((button) => {
            button.checked = true;
        });
        syncSelectedStationIdsFromDom();
    };

    const enableNoStations = () => {
        const stationList = getStationListElement();
        const stationButtons = stationList?.querySelectorAll('input[type="checkbox"]') ?? [];
        stationButtons.forEach((button) => {
            button.checked = false;
        });
        syncSelectedStationIdsFromDom();
    };

    const populateStationList = async () => {
        const stationNames = await fetchStationNames();
        const stationList = getStationListElement();
        if (!stationList) {
            store.dispatch({ type: AppActionType.SET_SELECTED_STATION_IDS, payload: [] });
            return;
        }

        stationNames.forEach((name) => {
            const listItem = document.createElement('li');
            const checkbox = document.createElement('input');
            checkbox.type = 'checkbox';
            checkbox.id = `station-${name}`;
            checkbox.value = name;
            checkbox.checked = true;
            checkbox.addEventListener('change', () => {
                syncSelectedStationIdsFromDom();
                onStationSelectionChanged();
            });
            const label = document.createElement('label');
            label.htmlFor = checkbox.id;
            label.textContent = name;
            listItem.appendChild(checkbox);
            listItem.appendChild(label);
            stationList.appendChild(listItem);
        });

        store.dispatch({ type: AppActionType.SET_SELECTED_STATION_IDS, payload: stationNames });

        if (loadingStationsPlaceholder) {
            loadingStationsPlaceholder.remove();
        }
    };

    return {
        populateStationList,
        enableAllStations,
        enableNoStations,
        syncSelectedStationIdsFromDom
    };
};
