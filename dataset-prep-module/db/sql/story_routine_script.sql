-- Disable foreign keys temporarily for safe schema modifications
PRAGMA foreign_keys = OFF;
BEGIN TRANSACTION;

-- 1. Create the parent 'stories' table
-- This holds the high-level routine information.
CREATE TABLE IF NOT EXISTS stories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    routine_name TEXT NOT NULL UNIQUE,
    description TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. Create the child 'story_prompts' table
-- This holds the individual keyframes mapped to a specific story.
CREATE TABLE IF NOT EXISTS story_prompts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    story_id INTEGER NOT NULL,
    frame_order INTEGER NOT NULL,
    filename_slug TEXT NOT NULL,
    prompt_text TEXT NOT NULL,
    FOREIGN KEY(story_id) REFERENCES stories(id) ON DELETE CASCADE
);

-- 3. Insert our seed data for the "Dental Hygiene" routine
INSERT INTO stories (routine_name, description)
VALUES ('Dental Hygiene', 'A 4-part cautionary tale about eating chocolate and getting a cavity, ending with brushing teeth.');

-- Get the ID of the story we just inserted to map the prompts (assuming it's ID 1 for a fresh table, but using a subquery is safer)
INSERT INTO story_prompts (story_id, frame_order, filename_slug, prompt_text) VALUES
((SELECT id FROM stories WHERE routine_name = 'Dental Hygiene'), 1, '01_bad_habit', 'ml0b0y, A single minimalist 2D flat vector illustration of an 8-year-old boy eating a giant chocolate bar, with messy brown chocolate smeared around his mouth and visibly dirty teeth. He is pushing away a green toothbrush. Solid cyan blue t-shirt...'),
((SELECT id FROM stories WHERE routine_name = 'Dental Hygiene'), 2, '02_discovery', 'ml0b0y, A single minimalist 2D flat vector illustration of an 8-year-old boy looking in a hand mirror, eyes wide in shock, pointing to a large, dark, decaying cavity on his tooth. Gross green "stinky" squiggly lines floating around his mouth. Solid cyan blue t-shirt...'),
((SELECT id FROM stories WHERE routine_name = 'Dental Hygiene'), 3, '03_pain', 'ml0b0y, A single minimalist 2D flat vector illustration of an 8-year-old boy wincing in severe pain, clutching his visibly swollen red jaw with both hands, and opening his mouth wide. Exaggerated tears welling in his eyes. Dark, gloomy background with jagged red "pain" lines radiating from his cheek. Solid cyan blue t-shirt...'),
((SELECT id FROM stories WHERE routine_name = 'Dental Hygiene'), 4, '04_resolution', 'ml0b0y, A single minimalist 2D flat vector illustration of an 8-year-old boy happily brushing his teeth with a green toothbrush, sparkling white teeth with bright white starburst "clean" symbols. Solid cyan blue t-shirt. Bright, sunny yellow background radiating warmth and happiness.');

COMMIT;
PRAGMA foreign_keys = ON;