const defaultApartmentsResponse = {
    count: 0,
    apartments: [],
    query_time: 0
};

const defaultFeatureCollection = {
    type: 'FeatureCollection',
    features: []
};

export const createApiClient = (baseUrl) => {
    const fetchStatus = async () => {
        try {
            const response = await fetch(`${baseUrl}/status`, {
                cache: 'no-store'
            });

            if (!response.ok) {
                throw new Error(`Status request failed: ${response.status}`);
            }

            return await response.json();
        } catch (error) {
            console.error('Error fetching backend status:', error);
            return null;
        }
    };

    const fetchApartments = async ({ bounds, withBBoxLimits, stationIds, withSpatialIndex, trackerId = null, signal = null }) => {
        try {
            const queryParams = new URLSearchParams();

            if (withBBoxLimits) {
                queryParams.set('polygons', JSON.stringify(bounds));
            }

            if (Array.isArray(stationIds)) {
                queryParams.set('station_ids', JSON.stringify(stationIds));
            }

            if (withSpatialIndex) {
                queryParams.set('spatial_index', 'true');
            }

            if (trackerId) {
                queryParams.set('tracker_id', trackerId);
            }

            const queryString = queryParams.toString();
            const response = await fetch(`${baseUrl}/apartments${queryString ? `?${queryString}` : ''}`, { signal });
            return await response.json();
        } catch (error) {
            if (error?.name === 'AbortError') {
                return {
                    ...defaultApartmentsResponse,
                    aborted: true
                };
            }

            console.error('Error fetching apartments:', error);
            return defaultApartmentsResponse;
        }
    };

    const fetchTrackerProgress = async (trackerId) => {
        try {
            const response = await fetch(`${baseUrl}/progress/${encodeURIComponent(trackerId)}`);

            if (response.status === 404) {
                return null;
            }

            if (!response.ok) {
                throw new Error(`Unexpected tracker response status: ${response.status}`);
            }

            const payload = await response.json();
            return payload.progress ?? null;
        } catch (error) {
            console.error('Error fetching query progress:', error);
            return null;
        }
    };

    const fetchStreetStatistics = async () => {
        try {
            const response = await fetch(`${baseUrl}/street-statistics`, {
                cache: 'no-store'
            });

            if (!response.ok) {
                throw new Error(`Street statistics request failed: ${response.status}`);
            }

            return await response.json();
        } catch (error) {
            console.error('Error fetching street statistics:', error);
            return {
                type: 'FeatureCollection',
                features: []
            };
        }
    };

    const fetchStationPolygons = async () => {
        try {
            const response = await fetch(`${baseUrl}/station_polygons`, {
                cache: 'no-store'
            });
            return await response.json();
        } catch (error) {
            console.error('Error fetching station polygons:', error);
            return {
                station_polygons: defaultFeatureCollection
            };
        }
    };

    const fetchStationNames = async () => {
        try {
            const response = await fetch(`${baseUrl}/station-names`);
            const payload = await response.json();
            return payload.station_names;
        } catch (error) {
            console.error('Error fetching station names:', error);
            return [];
        }
    };

    const fetchExactGeometryForApartment = async (apartmentId) => {
        try {
            const response = await fetch(`${baseUrl}/apartments/${encodeURIComponent(apartmentId)}/geometry`);
            if (!response.ok) {
                console.error(`Could not fetch exact geometry for apartment ${apartmentId}. Status: ${response.status}`);
                return null;
            }

            const payload = await response.json();
            return payload.geometry;
        } catch (error) {
            console.error('Error fetching exact apartment geometry:', error);
            return null;
        }
    };

    const fetchTextQuery = async (query) => {
        try {
            const response = await fetch(`${baseUrl}/query-text?query=${encodeURIComponent(query)}`);
            if (!response.ok) {
                console.error(`Text query failed. Status: ${response.status}`);
                return null;
            }
            return await response.json();
        } catch (error) {
            console.error('Error fetching text query:', error);
            return null;
        }
    };

    const fetchNoiseQuery = async (apartmentId, { timestep, startTime, endTime } = {}) => {
        try {
            const params = new URLSearchParams();
            if (timestep  != null) params.set('timestep',   timestep);
            if (startTime != null) params.set('start_time', startTime);
            if (endTime   != null) params.set('end_time',   endTime);
            const qs = params.toString();
            const url = `${baseUrl}/apartments/${encodeURIComponent(apartmentId)}/noise-query${qs ? `?${qs}` : ''}`;
            const response = await fetch(url, { cache: 'no-store' });
            if (!response.ok) {
                console.error(`Noise query failed: ${response.status}`);
                return null;
            }
            return await response.json();
        } catch (error) {
            console.error('Error fetching noise query:', error);
            return null;
        }
    };

    return {
        fetchStatus,
        fetchApartments,
        fetchTrackerProgress,
        fetchStreetStatistics,
        fetchStationPolygons,
        fetchStationNames,
        fetchExactGeometryForApartment,
        fetchTextQuery,
        fetchNoiseQuery,
    };
};
