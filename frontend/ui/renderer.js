const formatFilterDescription = (filters) => {
    const activeFilters = [];

    if (filters.spatialFilterEnabled) {
        activeFilters.push('Bounding box');
    }

    if (filters.filterByStationPolygons) {
        activeFilters.push('station filter');
    }

    if (filters.spatialIndexEnabled) {
        activeFilters.push('spatial index');
    }

    return activeFilters.length > 0 ? activeFilters.join(' + ') : 'None';
};

const refreshToggleButton = (button, isOn) => {
    if (!button) {
        return;
    }

    button.classList.toggle('is-on', isOn);
    button.setAttribute('aria-checked', String(isOn));
};

const applyControlAvailability = (button, isAvailable, unavailableTitle) => {
    if (!button) {
        return;
    }

    const unavailable = !isAvailable;
    button.disabled = unavailable;
    button.classList.toggle('is-disabled', unavailable);
    button.setAttribute('aria-disabled', String(unavailable));

    const row = button.closest('.switch-row');
    if (row) {
        row.classList.toggle('is-unavailable', unavailable);
    }

    if (unavailable && unavailableTitle) {
        button.title = unavailableTitle;
        return;
    }

    button.removeAttribute('title');
};

const formatTrackerLabel = (rawLabel) => {
    return String(rawLabel)
        .replace(/_/g, ' ')
        .replace(/\s+/g, ' ')
        .trim();
};

const getTrackerStages = (progressPayload) => {
    if (!progressPayload || typeof progressPayload !== 'object') {
        return [];
    }

    return Object.entries(progressPayload)
        .filter(([, stage]) => stage && typeof stage === 'object')
        .map(([label, stage]) => {
            const total = Number(stage.total);
            const processed = Number(stage.processed);

            if (!Number.isFinite(total) || !Number.isFinite(processed)) {
                return null;
            }

            const safeTotal = Math.max(0, total);
            const safeProcessed = Math.max(0, processed);
            const normalizedProcessed = safeTotal > 0 ? Math.min(safeProcessed, safeTotal) : safeProcessed;
            const percent = safeTotal > 0 ? Math.min(100, (normalizedProcessed / safeTotal) * 100) : 0;

            return {
                label: formatTrackerLabel(label),
                total: safeTotal,
                processed: normalizedProcessed,
                percent
            };
        })
        .filter(Boolean);
};

export const createRenderer = (refs) => {
    const renderTrackerProgress = (progressPayload) => {
        if (!refs.trackerProgressList) {
            return;
        }

        const stages = getTrackerStages(progressPayload);
        refs.trackerProgressList.replaceChildren();

        if (stages.length === 0) {
            const placeholder = document.createElement('div');
            placeholder.className = 'tracker-progress-empty';
            placeholder.textContent = 'Preparing tracker...';
            refs.trackerProgressList.appendChild(placeholder);
            return;
        }

        stages.forEach((stage) => {
            const item = document.createElement('div');
            item.className = 'tracker-progress-item';

            const labelRow = document.createElement('div');
            labelRow.className = 'tracker-progress-label-row';

            const label = document.createElement('span');
            label.textContent = stage.label;

            const value = document.createElement('span');
            value.className = 'tracker-progress-value';
            value.textContent = `${stage.processed}/${stage.total}`;

            const track = document.createElement('div');
            track.className = 'tracker-progress-track';

            const fill = document.createElement('div');
            fill.className = 'tracker-progress-fill';
            fill.style.width = `${stage.percent.toFixed(1)}%`;

            track.appendChild(fill);
            labelRow.appendChild(label);
            labelRow.appendChild(value);
            item.appendChild(labelRow);
            item.appendChild(track);
            refs.trackerProgressList.appendChild(item);
        });
    };

    const render = (state) => {
        if (refs.apartmentCountValue) {
            refs.apartmentCountValue.textContent = String(state.ui.apartmentCount);
        }

        if (refs.queryTimeValue) {
            refs.queryTimeValue.textContent = Number(state.ui.queryTimeMs).toFixed(2);
        }

        if (refs.loadingState) {
            refs.loadingState.textContent = state.ui.loadingMessage;
        }

        if (refs.filterDescriptionValue) {
            refs.filterDescriptionValue.textContent = formatFilterDescription(state.filters);
        }

        refreshToggleButton(refs.spatialFilterButton, state.filters.spatialFilterEnabled);
        refreshToggleButton(refs.spatialIndexButton, state.filters.spatialIndexEnabled);
        refreshToggleButton(refs.stationVisibilityButton, state.filters.showStationPolygons);
        refreshToggleButton(refs.apartmentsVisibilityButton, state.filters.showApartments);
        refreshToggleButton(refs.stationFilterButton, state.filters.filterByStationPolygons);
        refreshToggleButton(refs.streetStatisticsButton, state.filters.showStreetStatistics);

        applyControlAvailability(
            refs.spatialIndexButton,
            state.capabilities?.spatialIndexQueryAvailable !== false,
            'Spatial index is not built yet.'
        );
        applyControlAvailability(
            refs.streetStatisticsButton,
            state.capabilities?.streetStatisticsAvailable !== false,
            'Street statistics indices are not built yet.'
        );

        if (refs.trackerProgressPanel) {
            refs.trackerProgressPanel.classList.toggle('is-visible', state.ui.trackerVisible);
        }

        if (!state.ui.trackerVisible && refs.trackerProgressList) {
            refs.trackerProgressList.replaceChildren();
        }

        if (state.ui.trackerVisible) {
            renderTrackerProgress(state.ui.trackerProgress);
        }
    };

    return {
        render,
        renderTrackerProgress
    };
};
