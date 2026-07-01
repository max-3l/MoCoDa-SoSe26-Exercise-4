from typing import List, Protocol, runtime_checkable

from backend.data.ndShapes import IndexableSpatialObject, IndexableSpatioTemporalObject


@runtime_checkable
class SpatioTemporalIndex(Protocol):
    def bulk_load(self, points: List[IndexableSpatioTemporalObject]) -> None:
        """
        Bulk load a list of spatio-temporal points into the index.

        Arguments:
            points (List[IndexableSpatioTemporalObject]): A list of spatio-temporal points to be loaded into the index.
        """
        pass

    def temporal_query(self, timestep: float) -> List[IndexableSpatioTemporalObject]:
        """
        Return geometries which exist at the specified timestep.

        Arguments:
            timestep (float): The timestep to query.

        Returns:
            List[IndexableSpatioTemporalObject]: A list of spatio-temporal points existing at the specified timestep.
        """
        pass

    def temporal_interval_query(self, start_time: float, end_time: float) -> List[IndexableSpatioTemporalObject]:
        """
        Return geometries which exist in the specified time interval.

        Arguments:
            start_time (float): The start time of the interval.
            end_time (float): The end time of the interval.

        Returns:
            List[IndexableSpatioTemporalObject]: A list of spatio-temporal points existing in the specified time interval.
        """
        pass

    def spatio_temporal_query(
        self, geometry: IndexableSpatialObject, timestep: float
    ) -> List[IndexableSpatioTemporalObject]:
        """
        Return geometries which intersect the query geometry at a specific timestep.

        Arguments:
            geometry (IndexableSpatialObject): The spatial geometry to query.
            timestep (float): The timestep to query.

        Returns:
            List[IndexableSpatioTemporalObject]: A list of spatio-temporal points intersecting the query geometry at the specified timestep.
        """
        pass

    def spatio_temporal_interval_query(
        self, geometry: IndexableSpatialObject, start_time: float, end_time: float
    ) -> List[IndexableSpatioTemporalObject]:
        """
        Return geometries which intersect the query geometry across a time interval.

        Arguments:
            geometry (IndexableSpatialObject): The spatial geometry to query.
            start_time (float): The start time of the interval.
            end_time (float): The end time of the interval.

        Returns:
            List[IndexableSpatioTemporalObject]: A list of spatio-temporal points intersecting the query geometry across the specified time interval.
        """
        pass

    def spatial_query(self, geometry: IndexableSpatialObject) -> List[IndexableSpatioTemporalObject]:
        """
        Return geometries which intersect the query geometry across all timesteps.

        Arguments:
            geometry (IndexableSpatialObject): The spatial geometry to query.

        Returns:
            List[IndexableSpatioTemporalObject]: A list of spatio-temporal points intersecting the query geometry across all timesteps.
        """
        pass
