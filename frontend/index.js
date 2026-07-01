import { createApiClient } from './services/apiClient.js';
import { createMapManager } from './map/mapManager.js';
import { createApartmentsWorkflow } from './state/apartmentsWorkflow.js';
import { createApartmentGeometryWorkflow } from './state/apartmentGeometryWorkflow.js';
import { isFeatureCollection, mapApartmentsToGeojson } from './state/geojsonUtils.js';
import { AppActionType, initialAppState, reduceAppState } from './state/reducer.js';
import { createEffects } from './state/effects.js';
import { registerAppEffects } from './state/registerAppEffects.js';
import { createStationsWorkflow } from './state/stationsWorkflow.js';
import { createStreetStatisticsWorkflow } from './state/streetStatisticsWorkflow.js';
import { createStore } from './state/store.js';
import { createControlsBinder } from './ui/controlsBinder.js';
import { createRenderer } from './ui/renderer.js';
import { createStationListController } from './ui/stationListController.js';

const BASE_URL = 'http://localhost:5001';

const apartmentCountValue = document.querySelector('#apartment-count-value');
const queryTimeValue = document.querySelector('#query-time-value');
const loadingState = document.querySelector('#loading-state');
const filterDescriptionValue = document.querySelector('#filter-description-value');
const loadingStationsPlaceholder = document.querySelector('#loading-stations');
const trackerProgressPanel = document.querySelector('#tracker-progress');
const trackerProgressList = document.querySelector('#tracker-progress-list');

const store = createStore(reduceAppState, initialAppState);
const effects = createEffects(store);
const apiClient = createApiClient(BASE_URL);

const dispatch = effects.dispatch;
const get_state = effects.getState;

const renderer = createRenderer({
    apartmentCountValue,
    queryTimeValue,
    loadingState,
    filterDescriptionValue,
    trackerProgressPanel,
    trackerProgressList,
    spatialFilterButton: document.getElementById('toggle-spatial-index-btn'),
    spatialIndexButton: document.getElementById('toggle-spatial-index-query-btn'),
    apartmentsVisibilityButton: document.getElementById('toggle-apartments-btn'),
    stationVisibilityButton: document.getElementById('toggle-station-btn'),
    stationFilterButton: document.getElementById('toggle-station-filter-btn'),
    streetStatisticsButton: document.getElementById('toggle-street-statistics-btn')
});

effects.subscribe((state) => {
    renderer.render(state);
});

renderer.render(get_state());

const mapManager = createMapManager({ maplibregl });
mapManager.init();

const streetStatisticsWorkflow = createStreetStatisticsWorkflow({
    apiClient,
    mapManager
});

const set_street_statistics_visibility = streetStatisticsWorkflow.setStreetStatisticsVisibility;
const update_street_statistics_on_map = streetStatisticsWorkflow.updateStreetStatisticsOnMap;

// ── Noise panel ─────────────────────────────────────────────────────────────
const noisePanel         = document.getElementById('noise-panel');
const noisePanelApartment = document.getElementById('noise-panel-apartment');
const noiseTimestepInput = document.getElementById('noise-timestep');
const noiseStartInput    = document.getElementById('noise-start');
const noiseEndInput      = document.getElementById('noise-end');
const runNoiseBtn        = document.getElementById('run-noise-query');
const closePanelBtn      = document.getElementById('noise-panel-close');
const noiseResults       = document.getElementById('noise-results');
const noiseResultsBody   = document.getElementById('noise-results-body');

let _noiseApartmentId = null;

const epochToLabel = (epoch) =>
    new Date(parseInt(epoch) * 1000).toLocaleString('en-GB', {
        timeZone: 'UTC',
        weekday: 'short', year: 'numeric', month: 'short', day: 'numeric',
        hour: '2-digit', minute: '2-digit',
    }) + ' UTC';

const noiseTimestepVal = document.getElementById('noise-timestep-val');
const noiseStartVal    = document.getElementById('noise-start-val');
const noiseEndVal      = document.getElementById('noise-end-val');

const updateSliderLabels = () => {
    if (noiseTimestepInput.value) noiseTimestepVal.textContent = epochToLabel(noiseTimestepInput.value);
    if (noiseStartInput.value)    noiseStartVal.textContent    = epochToLabel(noiseStartInput.value);
    if (noiseEndInput.value)      noiseEndVal.textContent      = epochToLabel(noiseEndInput.value);
};

noiseTimestepInput.addEventListener('input', updateSliderLabels);
noiseStartInput.addEventListener('input', updateSliderLabels);
noiseEndInput.addEventListener('input', updateSliderLabels);

const fmt = (v, decimals = 1) =>
    v == null ? { text: '—', cls: 'null-val' } : { text: v.toFixed(decimals), cls: '' };

const showNoisePanel = ({ id }) => {
    _noiseApartmentId = id;
    noisePanelApartment.textContent = `Apartment: ${id}`;
    noiseResults.style.display = 'none';
    noiseResultsBody.innerHTML = '';
    noisePanel.classList.add('is-open');
};

closePanelBtn.addEventListener('click', () => {
    noisePanel.classList.remove('is-open');
    _noiseApartmentId = null;
});

runNoiseBtn.addEventListener('click', async () => {
    if (!_noiseApartmentId) return;

    runNoiseBtn.disabled = true;
    runNoiseBtn.textContent = 'Running…';
    noiseResults.style.display = 'none';
    noiseResultsBody.innerHTML = '';

    const timestep  = parseInt(noiseTimestepInput.value);
    const startTime = parseInt(noiseStartInput.value);
    const endTime   = parseInt(noiseEndInput.value);

    const results = await apiClient.fetchNoiseQuery(_noiseApartmentId, { timestep, startTime, endTime });

    runNoiseBtn.disabled = false;
    runNoiseBtn.textContent = 'Run Queries';

    if (!results) return;

    for (const [indexName, r] of Object.entries(results)) {
        if (indexName === 'error') continue;
        const tr = document.createElement('tr');

        const cells = [
            { text: indexName, cls: '' },
            fmt(r.q1_noise_db), { text: r.q1_time_ms?.toFixed(2) ?? '—', cls: '' },
            fmt(r.q2_noise_db), { text: r.q2_time_ms?.toFixed(2) ?? '—', cls: '' },
            fmt(r.q3_noise_db), { text: r.q3_time_ms?.toFixed(2) ?? '—', cls: '' },
            fmt(r.q4_noise_db), { text: r.q4_time_ms?.toFixed(2) ?? '—', cls: '' },
        ];

        for (const { text, cls } of cells) {
            const td = document.createElement('td');
            td.textContent = text;
            if (cls) td.className = cls;
            tr.appendChild(td);
        }

        noiseResultsBody.appendChild(tr);
    }

    noiseResults.style.display = 'block';
});
// ────────────────────────────────────────────────────────────────────────────

const apartmentGeometryWorkflow = createApartmentGeometryWorkflow({
    store,
    apiClient,
    mapManager,
    onApartmentSelected: showNoisePanel,
});

const display_apartments_on_map = (apartments_geojson) => {
    mapManager.displayApartments(apartments_geojson, apartmentGeometryWorkflow.onApartmentPointClick);
};

const get_selected_station_ids = () => {
    return get_state().stations.selectedStationIds;
};

const apartmentsWorkflow = createApartmentsWorkflow({
    store,
    getState: get_state,
    apiClient,
    mapManager,
    getSelectedStationIds: get_selected_station_ids,
    mapApartmentsToGeojson,
    onApartmentsGeojson: display_apartments_on_map
});

const update_apartments = apartmentsWorkflow.updateApartments;

const stationsWorkflow = createStationsWorkflow({
    getState: get_state,
    apiClient,
    mapManager,
    getSelectedStationIds: get_selected_station_ids
});

const set_station_polygons_visibility = stationsWorkflow.setStationPolygonsVisibility;
const update_station_polygons_on_map = stationsWorkflow.updateStationPolygonsOnMap;

const on_station_selection_changed = async () => {
    await dispatch({ type: AppActionType.STATION_SELECTION_CHANGED });
};

const stationListController = createStationListController({
    store,
    loadingStationsPlaceholder,
    fetchStationNames: stationsWorkflow.fetchStationNames,
    onStationSelectionChanged: on_station_selection_changed
});

const enable_all_stations = stationListController.enableAllStations;
const enable_no_stations = stationListController.enableNoStations;
const populate_station_list = stationListController.populateStationList;

const set_apartments_visibility = mapManager.setApartmentsVisibility;

registerAppEffects(effects, {
    store,
    updateApartments: update_apartments,
    setStationPolygonsVisibility: set_station_polygons_visibility,
    updateStreetStatisticsOnMap: update_street_statistics_on_map,
    setStreetStatisticsVisibility: set_street_statistics_visibility,
    updateStationPolygonsOnMap: update_station_polygons_on_map,
    setApartmentsVisibility: set_apartments_visibility
});

const controlsBinder = createControlsBinder({
    dispatch,
    onEnableAllStations: enable_all_stations,
    onEnableNoStations: enable_no_stations,
    onStationSelectionChanged: on_station_selection_changed
});

const initializeFeatureAvailability = async () => {
    const status = await apiClient.fetchStatus();
    if (!status) {
        return;
    }

    await dispatch({
        type: AppActionType.SET_FEATURE_AVAILABILITY,
        payload: {
            spatialIndexQueryAvailable: Boolean(status.rtree_indexed_geometries),
            streetStatisticsAvailable: Boolean(status.street_statistics_index_available)
        }
    });

    // Configure noise sliders from actual flight data time range
    const minT = status.flight_data_min_time;
    const maxT = status.flight_data_max_time;
    const step = status.flight_bin_seconds ?? 300;
    if (minT != null && maxT != null) {
        for (const slider of [noiseTimestepInput, noiseStartInput, noiseEndInput]) {
            slider.min  = minT;
            slider.max  = maxT;
            slider.step = step;
        }
        noiseTimestepInput.value = Math.min(Math.max(status.flight_default_timestep        ?? minT, minT), maxT);
        noiseStartInput.value    = Math.min(Math.max(status.flight_default_interval_start  ?? minT, minT), maxT);
        noiseEndInput.value      = Math.min(Math.max(status.flight_default_interval_end    ?? maxT, minT), maxT);
        updateSliderLabels();
    }
};

const descriptionInput = document.getElementById('description-input');
const runDescriptionSearchBtn = document.getElementById('run-description-search');
const clearDescriptionSearchBtn = document.getElementById('clear-description-search');

const clearTextSearch = () => {
    descriptionInput.value = '';
    document.getElementById('query-results-container').style.display = 'none';
    document.getElementById('query-results-body').innerHTML = '';
    mapManager.displayTextQueryResults({ type: 'FeatureCollection', features: [] });
};

clearDescriptionSearchBtn.addEventListener('click', clearTextSearch);

runDescriptionSearchBtn.addEventListener('click', async () => {
    const query = descriptionInput.value;
    if (!query) return;

    const results = await apiClient.fetchTextQuery(query);
    if (!results) return;

    const tableBody = document.getElementById('query-results-body');
    tableBody.innerHTML = '';
    
    const container = document.getElementById('query-results-container');
    container.style.display = 'block';

    const apartmentsGeojson = { type: 'FeatureCollection', features: [] };

    for (const [indexName, result] of Object.entries(results)) {
        if (indexName === 'error') continue;

        const tr = document.createElement('tr');
        
        const tdName = document.createElement('td');
        tdName.style.padding = '4px';
        tdName.style.borderBottom = '1px solid #e2e8f0';
        tdName.textContent = indexName;
        tr.appendChild(tdName);
        
        const tdTime = document.createElement('td');
        tdTime.style.padding = '4px';
        tdTime.style.borderBottom = '1px solid #e2e8f0';
        tdTime.textContent = typeof result.query_time === 'number' ? result.query_time.toFixed(2) : 'N/A';
        tr.appendChild(tdTime);
        
        const tdSim = document.createElement('td');
        tdSim.style.padding = '4px';
        tdSim.style.borderBottom = '1px solid #e2e8f0';
        tdSim.textContent = typeof result.similarity === 'number' ? result.similarity.toFixed(4) : 'N/A';
        tr.appendChild(tdSim);
        
        tableBody.appendChild(tr);

        const apt = result.apartment_result;
        if (apt && apt.poi) {
            apartmentsGeojson.features.push({
                type: 'Feature',
                properties: {
                    id: apt.id,
                    title: apt.title,
                    price: apt.cold_price,
                    rooms: apt.num_rooms,
                    area: apt.size_m2,
                    description: apt.description,
                    modelName: indexName,
                    similarity: result.similarity,
                },
                geometry: {
                    type: 'Point',
                    coordinates: [apt.poi.lon, apt.poi.lat]
                }
            });
        }
    }

    mapManager.displayTextQueryResults(apartmentsGeojson);
});

mapManager.onLoad(async () => {
    await initializeFeatureAvailability();
    controlsBinder.bindControls();
    await populate_station_list();
    await update_station_polygons_on_map();
    await update_apartments();
});
