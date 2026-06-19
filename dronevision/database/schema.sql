-- =========================================================
-- DroneVision AI - Database Schema
-- Compatible with MySQL (production) and SQLite (dev, with
-- minor syntax differences handled automatically by SQLAlchemy)
-- =========================================================

CREATE DATABASE IF NOT EXISTS dronevision;
USE dronevision;

-- ---------------------------------------------------------
-- USERS TABLE
-- Stores registered users and admins
-- ---------------------------------------------------------
CREATE TABLE users (
    user_id     INT AUTO_INCREMENT PRIMARY KEY,
    name        VARCHAR(120) NOT NULL,
    email       VARCHAR(150) NOT NULL UNIQUE,
    password    VARCHAR(255) NOT NULL,          -- hashed (werkzeug)
    role        ENUM('user', 'admin') DEFAULT 'user',
    created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- ---------------------------------------------------------
-- IMAGES TABLE
-- One row per uploaded drone image
-- ---------------------------------------------------------
CREATE TABLE images (
    image_id     INT AUTO_INCREMENT PRIMARY KEY,
    user_id      INT NOT NULL,
    image_name   VARCHAR(255) NOT NULL,
    upload_date  DATETIME DEFAULT CURRENT_TIMESTAMP,
    image_path   VARCHAR(255) NOT NULL,         -- original uploaded image
    result_path  VARCHAR(255),                  -- YOLOv8 annotated image
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
);

-- ---------------------------------------------------------
-- DETECTIONS TABLE
-- Aggregated detection counts per object class, per image
-- ---------------------------------------------------------
CREATE TABLE detections (
    detection_id      INT AUTO_INCREMENT PRIMARY KEY,
    image_id          INT NOT NULL,
    object_name       VARCHAR(100) NOT NULL,
    confidence_score  FLOAT NOT NULL,           -- average confidence (0-1)
    count             INT NOT NULL,             -- number of objects of this class
    detected_at       DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (image_id) REFERENCES images(image_id) ON DELETE CASCADE
);

-- ---------------------------------------------------------
-- Useful queries
-- ---------------------------------------------------------

-- Total objects detected by a user
-- SELECT SUM(d.count) AS total_objects
-- FROM detections d
-- JOIN images i ON d.image_id = i.image_id
-- WHERE i.user_id = ?;

-- Object counts grouped by class for a user (for charts)
-- SELECT d.object_name, SUM(d.count) AS total
-- FROM detections d
-- JOIN images i ON d.image_id = i.image_id
-- WHERE i.user_id = ?
-- GROUP BY d.object_name;

-- Detection history for a user (most recent first)
-- SELECT image_id, image_name, upload_date
-- FROM images
-- WHERE user_id = ?
-- ORDER BY upload_date DESC
-- LIMIT 10;

-- Admin: system-wide analytics
-- SELECT COUNT(*) FROM users;
-- SELECT COUNT(*) FROM images;
-- SELECT COUNT(*) FROM detections;
