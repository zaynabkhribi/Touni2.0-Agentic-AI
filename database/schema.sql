-- Schema of the Touni tourism database (SQLite). Three tables linked by foreign keys.
-- The values are illustrative project data, not official figures.
PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS transport_routes;
DROP TABLE IF EXISTS attractions;
DROP TABLE IF EXISTS cities;

CREATE TABLE cities (
    city_id      INTEGER PRIMARY KEY,
    name         TEXT    NOT NULL UNIQUE,
    region       TEXT    NOT NULL CHECK (region IN ('Nord', 'Sahel', 'Centre', 'Sud')),
    is_coastal   INTEGER NOT NULL CHECK (is_coastal IN (0, 1)),
    has_airport  INTEGER NOT NULL CHECK (has_airport IN (0, 1)),
    best_season  TEXT    NOT NULL
);

CREATE TABLE attractions (
    attraction_id   INTEGER PRIMARY KEY,
    city_id         INTEGER NOT NULL REFERENCES cities(city_id),
    name            TEXT    NOT NULL,
    category        TEXT    NOT NULL CHECK (category IN ('histoire', 'religieux', 'musée', 'nature', 'plage', 'marché', 'art', 'cinéma')),
    entry_fee_tnd   REAL    NOT NULL CHECK (entry_fee_tnd >= 0),
    avg_visit_hours REAL    NOT NULL CHECK (avg_visit_hours > 0),
    family_friendly INTEGER NOT NULL CHECK (family_friendly IN (0, 1))
);

CREATE TABLE transport_routes (
    route_id           INTEGER PRIMARY KEY,
    from_city_id       INTEGER NOT NULL REFERENCES cities(city_id),
    to_city_id         INTEGER NOT NULL REFERENCES cities(city_id),
    mode               TEXT    NOT NULL CHECK (mode IN ('train', 'louage', 'bus')),
    price_tnd          REAL    NOT NULL CHECK (price_tnd > 0),
    duration_min       INTEGER NOT NULL CHECK (duration_min > 0),
    daily_departures   INTEGER NOT NULL CHECK (daily_departures > 0),
    CHECK (from_city_id <> to_city_id)
);

CREATE INDEX idx_attractions_city ON attractions(city_id);
CREATE INDEX idx_routes_from ON transport_routes(from_city_id);
CREATE INDEX idx_routes_to ON transport_routes(to_city_id);
