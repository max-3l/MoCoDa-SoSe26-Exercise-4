export const createStreetStatisticsWorkflow = (deps) => {
    const {
        apiClient,
        mapManager
    } = deps;

    const setStreetStatisticsVisibility = (visible) => {
        mapManager.setStreetStatisticsVisibility(visible);
    };

    const updateStreetStatisticsOnMap = async () => {
        const streetStats = await apiClient.fetchStreetStatistics();
        mapManager.updateStreetStatistics(streetStats.street_polygons);
    };

    return {
        setStreetStatisticsVisibility,
        updateStreetStatisticsOnMap
    };
};
