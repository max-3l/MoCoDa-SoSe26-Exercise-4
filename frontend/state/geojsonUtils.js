export const isFeatureCollection = (value) => {
    return value && value.type === 'FeatureCollection' && Array.isArray(value.features);
};

export const isFeature = (value) => {
    return value && value.type === 'Feature' && value.geometry;
};

export const mapApartmentToGeojson = (apartment) => {
    if (isFeature(apartment)) {
        return apartment;
    }

    return {
        type: 'Feature',
        geometry: {
            type: 'Point',
            coordinates: [apartment.poi.lon, apartment.poi.lat]
        },
        properties: {
            id: apartment.id,
            geometry_id: apartment.poi.geometry_id ?? null
        }
    };
};

export const mapApartmentsToGeojson = (apartments) => {
    if (isFeatureCollection(apartments)) {
        return apartments;
    }

    if (Array.isArray(apartments) && apartments.every(isFeature)) {
        return {
            type: 'FeatureCollection',
            features: apartments
        };
    }

    return {
        type: 'FeatureCollection',
        features: apartments.map(mapApartmentToGeojson)
    };
};
