from typing import Optional

from backend.data.models import IndexableSpatialObject
from backend.indices.spatiotemporal.interface import SpatioTemporalIndex

# We want to answer the following questions:
# 1. By clicking on an apartment, what is the average noise pollution at a given timestep - spatio temporal query
# 2. By clicking on an apartment, what is the average noise pollution over a time interval - spatio temporal interval query
# 3. What is the average noise pollution across the city at a given timestep - temporal query
# 4. What is the average noise pollution across the city over a time interval - temporal interval query
#
# All four are answerable by any index implementing `SpatioTemporalIndex`
# (HRTreeIndex, MVRTreeIndex, RTree3DIndex, ...), so the functions below take
# the index as a parameter instead of being tied to one implementation.

# Flight data timestamps are aligned to 1-minute bin boundaries (see
# load_spatio_temporal_data() in backend/data/data.py).
BIN_SECONDS = 60


def _bin(epoch: int) -> int:
    return (epoch // BIN_SECONDS) * BIN_SECONDS

def default_timestep(min_time: int, max_time: int) -> int:
    """Default single timestep for the "point in time" queries (Q1/Q3): the
    bin-aligned midpoint of the loaded flight data's time range."""
    return _bin((min_time + max_time) // 2)


def avg_noise(points) -> Optional[float]:
    """
    Average the `peak_noise_db` metadata carried by a list of spatio-temporal
    points, ignoring points that don't have it, and returning None if no
    point has it (in particular, if `points` is empty).

    Each point returned by a SpatioTemporalIndex query is an
    IndexableSpatioTemporalObject. Domain metadata like the noise level
    lives in its `.extras` dict, not as a dedicated attribute. See
    `load_spatio_temporal_data()` in backend/data/data.py, which sets
    `point.extras['peak_noise_db']` while building the flight dataset.

    dB is a logarithmic scale, so the plain arithmetic mean of several dB
    readings is *not* the correct average noise level. It understates how
    loud things actually are, since it weighs a quiet and a loud reading
    equally instead of by their actual acoustic power. The physically
    correct average converts each reading to a linear power scale, averages 
    that, and converts the result back to dB:

        avg_db = 10 * log10(mean(10 ** (db_i / 10) for db_i in dbs))

    The result must still be reported in dB.
    """
    raise NotImplementedError("avg_noise is not implemented yet.")


def noise_at_apartment_timestep(
    index: SpatioTemporalIndex,
    apartment_geometry: IndexableSpatialObject,
    timestep: int,
) -> Optional[float]:
    """Q1: average noise overlapping the apartment at the given timestep. Spatio-temporal query."""
    raise NotImplementedError("noise_at_apartment_timestep is not implemented yet.")


def noise_at_apartment_interval(
    index: SpatioTemporalIndex,
    apartment_geometry: IndexableSpatialObject,
    start_time: int,
    end_time: int,
) -> Optional[float]:
    """Q2: average noise overlapping the apartment over the given time interval. Spatio-temporal interval query."""
    raise NotImplementedError("noise_at_apartment_interval is not implemented yet.")


def noise_city_timestep(
    index: SpatioTemporalIndex,
    timestep: int,
) -> Optional[float]:
    """Q3: average noise across all active aircraft at the given timestep. Temporal query."""
    raise NotImplementedError("noise_city_timestep is not implemented yet.")


def noise_city_interval(
    index: SpatioTemporalIndex,
    start_time: int,
    end_time: int,
) -> Optional[float]:
    """Q4: average noise across all active aircraft over the given time interval. Temporal interval query."""
    raise NotImplementedError("noise_city_interval is not implemented yet.")
