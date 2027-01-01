
-- ============================================================
-- TOUNI: TUNISIA REFERENCE DATABASE
-- Version: 1.0
-- Database: SQLite
-- Reference date: 2026-12-27
--
-- Sources:
-- UNESCO World Heritage
-- UNESCO Intangible Cultural Heritage
-- UNESCO Man and the Biosphere Programme
-- UNICEF Tunisia / administrative governorate map
--
-- Only documented institutional records are included.
-- ============================================================

PRAGMA foreign_keys = ON;

-- ============================================================
-- TABLE 1: DATA SOURCES
-- ============================================================

CREATE TABLE IF NOT EXISTS data_sources (
    source_id INTEGER PRIMARY KEY,
    organization TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    source_url TEXT NOT NULL,
    last_checked DATE NOT NULL
);

INSERT OR IGNORE INTO data_sources VALUES
(1, 'UNESCO',
 'World Heritage List - Tunisia',
 'https://whc.unesco.org/en/statesparties/tn/',
 '2026-12-27'),

(2, 'UNESCO',
 'Intangible Cultural Heritage - Tunisia',
 'https://ich.unesco.org/en/state/tunisia-TN',
 '2026-12-27'),

(3, 'UNESCO',
 'Man and the Biosphere Programme - Tunisia',
 'https://www.unesco.org/en/mab/list',
 '2026-12-27'),

(4, 'UNICEF Tunisia',
 'Map of Tunisia administrative governorates',
 'https://www.unicef.org/tunisia/media/8566/file/Annual%20partnership%20report%20-%20UNICEF%20Tunisia%20-%202024%20-%20ENGLISH.pdf.pdf',
 '2026-12-27');


-- ============================================================
-- TABLE 2: GOVERNORATES
-- Tunisia has 24 administrative governorates.
-- ============================================================

CREATE TABLE IF NOT EXISTS governorates (
    governorate_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    country TEXT NOT NULL DEFAULT 'Tunisia',
    source_id INTEGER NOT NULL,
    FOREIGN KEY (source_id)
        REFERENCES data_sources(source_id)
);

INSERT OR IGNORE INTO governorates
(governorate_id, name, source_id)
VALUES
(1,  'Tunis', 4),
(2,  'Ariana', 4),
(3,  'Ben Arous', 4),
(4,  'Manouba', 4),
(5,  'Bizerte', 4),
(6,  'Nabeul', 4),
(7,  'Zaghouan', 4),
(8,  'Béja', 4),
(9,  'Jendouba', 4),
(10, 'Le Kef', 4),
(11, 'Siliana', 4),
(12, 'Sousse', 4),
(13, 'Monastir', 4),
(14, 'Mahdia', 4),
(15, 'Kairouan', 4),
(16, 'Kasserine', 4),
(17, 'Sidi Bouzid', 4),
(18, 'Sfax', 4),
(19, 'Gabès', 4),
(20, 'Medenine', 4),
(21, 'Tataouine', 4),
(22, 'Gafsa', 4),
(23, 'Tozeur', 4),
(24, 'Kebili', 4);


-- ============================================================
-- TABLE 3: UNESCO WORLD HERITAGE SITES
-- 9 cultural properties + 1 natural property.
-- ============================================================

CREATE TABLE IF NOT EXISTS world_heritage_sites (
    site_id INTEGER PRIMARY KEY,
    site_name TEXT NOT NULL UNIQUE,
    inscription_year INTEGER NOT NULL,
    heritage_type TEXT NOT NULL
        CHECK (heritage_type IN ('Cultural', 'Natural')),
    source_id INTEGER NOT NULL,
    FOREIGN KEY (source_id)
        REFERENCES data_sources(source_id)
);

INSERT OR IGNORE INTO world_heritage_sites
(site_id, site_name, inscription_year, heritage_type, source_id)
VALUES
(1, 'Amphitheatre of El Jem', 1979, 'Cultural', 1),

(2, 'Archaeological Site of Carthage', 1979, 'Cultural', 1),

(3, 'Medina of Tunis', 1979, 'Cultural', 1),

(4, 'Ichkeul National Park', 1980, 'Natural', 1),

(5, 'Punic Town of Kerkuane and its Necropolis',
 1985, 'Cultural', 1),

(6, 'Kairouan', 1988, 'Cultural', 1),

(7, 'Medina of Sousse', 1988, 'Cultural', 1),

(8, 'Dougga / Thugga', 1997, 'Cultural', 1),

(9, 'Djerba: Testimony to a settlement pattern in an island territory',
 2023, 'Cultural', 1),

(10, 'Village of Sidi Bou Saïd', 2026, 'Cultural', 1);


-- ============================================================
-- TABLE 4: INTANGIBLE CULTURAL HERITAGE
-- 12 Tunisian inscriptions in UNESCO's Representative List.
-- ============================================================

CREATE TABLE IF NOT EXISTS intangible_heritage (
    heritage_id INTEGER PRIMARY KEY,
    element_name TEXT NOT NULL UNIQUE,
    inscription_year INTEGER NOT NULL,
    list_name TEXT NOT NULL
        DEFAULT 'Representative List of the Intangible Cultural Heritage of Humanity',
    source_id INTEGER NOT NULL,
    FOREIGN KEY (source_id)
        REFERENCES data_sources(source_id)
);

INSERT OR IGNORE INTO intangible_heritage
(heritage_id, element_name, inscription_year, source_id)
VALUES
(1, 'Pottery skills of the women of Sejnane',
 2018, 2),

(2, 'Knowledge, know-how and practices pertaining to the production and consumption of couscous',
 2020, 2),

(3, 'Charfia fishing in the Kerkennah Islands',
 2020, 2),

(4, 'Arabic calligraphy: knowledge, skills and practices',
 2021, 2),

(5, 'Date palm: knowledge, skills, traditions and practices',
 2022, 2),

(6, 'Harissa: knowledge, skills and culinary and social practices',
 2022, 2),

(7, 'Arts, skills and practices associated with engraving on metals (gold, silver and copper)',
 2023, 2),

(8, 'Performing arts among the Twāyef of Ghbonten',
 2024, 2),

(9, 'Arabic Kohl',
 2025, 2),

(10, 'Oud instrument: practices, skills and performing arts',
 2026, 2),

(11, 'Al Saafiyat and plant fibers: craft and social traditions',
 2026, 2),

(12, 'Henna: rituals, aesthetic and social practices',
 2026, 2);


-- ============================================================
-- TABLE 5: UNESCO BIOSPHERE RESERVES
-- Four Tunisian reserves listed by UNESCO's MAB programme.
-- ============================================================

CREATE TABLE IF NOT EXISTS biosphere_reserves (
    reserve_id INTEGER PRIMARY KEY,
    reserve_name TEXT NOT NULL UNIQUE,
    programme TEXT NOT NULL
        DEFAULT 'UNESCO Man and the Biosphere Programme',
    source_id INTEGER NOT NULL,
    FOREIGN KEY (source_id)
        REFERENCES data_sources(source_id)
);

INSERT OR IGNORE INTO biosphere_reserves
(reserve_id, reserve_name, source_id)
VALUES
(1, 'Djebel Bou-Hedma', 3),
(2, 'Djebel Chambi', 3),
(3, 'Ichkeul', 3),
(4, 'Iles Zembra et Zembreta', 3);


-- ============================================================
-- BASIC DATABASE VALIDATION
-- ============================================================

SELECT 'Governorates' AS table_name, COUNT(*) AS total
FROM governorates

UNION ALL

SELECT 'World Heritage Sites', COUNT(*)
FROM world_heritage_sites

UNION ALL

SELECT 'Intangible Heritage', COUNT(*)
FROM intangible_heritage

UNION ALL

SELECT 'Biosphere Reserves', COUNT(*)
FROM biosphere_reserves

UNION ALL

SELECT 'Data Sources', COUNT(*)
FROM data_sources;

PRAGMA foreign_key_check;
