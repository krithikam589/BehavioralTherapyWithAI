-- ==========================================
-- 1. CREATE GLOBAL STYLES TABLE
-- ==========================================
-- This table holds the global aesthetic rules for your app.
CREATE TABLE IF NOT EXISTS claro3l.app_styles (
    id INT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    style_name TEXT NOT NULL UNIQUE,
    style_prefix TEXT NOT NULL,
    style_suffix TEXT NOT NULL,
    negative_prompt TEXT
);

-- Insert your highly optimized educational vector style
INSERT INTO claro3l.app_styles (style_name, style_prefix, style_suffix, negative_prompt) VALUES (
    'Educational Vector',
    'Minimalist 2D flat vector illustration of',
    ', thick black cel-shaded outlines. Restricted color palette of 4 colors, zero shading, zero gradients, no textures. Pure solid white background. High contrast, simple geometric shapes, cognitive multimedia coherence principle, educational illustration.',
    '3d render, photorealistic, gradients, shading, shadows, complex backgrounds, realistic textures, messy lines'
);

-- ==========================================
-- 2. CHARACTER CONFIG TABLE
-- ==========================================
-- We ensure the character table ONLY holds physical identity and default clothes.
create TABLE IF NOT EXISTS claro3l.character_config (
    id INT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    character_name TEXT NOT NULL UNIQUE,
    trigger_word TEXT NOT NULL,
    init_image_id TEXT DEFAULT '',
    core_physical TEXT NOT NULL,
    default_outfit TEXT NOT NULL,
    addon_positive_prompt TEXT DEFAULT '',
    addon_negative_prompt TEXT DEFAULT '',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Insert Milo (Boy)
INSERT INTO claro3l.character_config (character_name, trigger_word, init_image_id, core_physical, default_outfit) VALUES (
    'Milo',
    'chrm1L0',
    'f78ca795-7988-4a27-bfdb-a56265e0a6b1',
    'a single 8 year old boy',
    'wearing a simple solid cyan blue t-shirt and flat grey shorts'
);

-- Insert Ivy (Girl)
INSERT INTO claro3l.character_config (character_name, trigger_word, init_image_id, core_physical, default_outfit) VALUES (
    'Ivy',
    'chr1Vy',
    '8c90397d-883f-4b66-9ae8-46c7292fb936',
    'a single 8 year old girl',
    'wearing a pink color frock, hairband and girly shoes'
);

-- ==========================================
-- 3. ACTION CATEGORY & ACTION PROMPTS TABLES
-- ==========================================
CREATE TABLE IF NOT EXISTS claro3l.action_category(
    id INT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    category_name TEXT NOT NULL UNIQUE, -- e.g., 'Baseline', 'Dental Hygiene', 'Mealtime', 'Morning'
    category_type TEXT NOT NULL CHECK(category_type IN ('baseline', 'routine')), -- Enforces categorization
    category_desc TEXT DEFAULT '',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

INSERT INTO claro3l.action_category (category_name, category_type, category_desc) VALUES
('Facial Mapping','baseline','A single close-up headshot of'),
('Interaction', 'baseline', 'Full body shot, completely centered'),
('Rotations', 'baseline','Full body shot, completely centered'),
('Full Body', 'baseline','Full body shot, completely centered'),
('Dental Hygiene', 'routine',''),
('Mealtime', 'routine',''),
('Morning', 'routine','');

CREATE TABLE IF NOT EXISTS claro3l.action_prompts(
    id INT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    character_id INTEGER NOT NULL,
    category_id INTEGER NOT NULL,
    action_name TEXT NOT NULL,
    base_prompt TEXT NOT NULL, -- The minimized template with placeholders
    generated_output_id TEXT DEFAULT '',
    image_exists INTEGER DEFAULT 0, -- Standard SQLite integer mapping for booleans (0 or 1)
    addon_positive_prompt TEXT DEFAULT '',
    addon_negative_prompt TEXT DEFAULT '',
    FOREIGN KEY(character_id) REFERENCES claro3l.character_config(id) ON DELETE CASCADE,
    FOREIGN KEY(category_id) REFERENCES claro3l.action_category(id) ON DELETE RESTRICT,
    -- Keeps character compositions unique per category and action name
    UNIQUE(character_id, category_id, action_name, base_prompt)
);


-- 1. Create the parent 'stories' table
-- This holds the high-level routine information.
CREATE TABLE IF NOT EXISTS claro3l.stories(
    id INT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    routine_name TEXT NOT NULL UNIQUE,
    description TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. Create the child 'story_prompts' table
-- This holds the individual keyframes mapped to a specific story.
CREATE TABLE IF NOT EXISTS claro3l.story_prompts(
    id INT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    story_id INTEGER NOT NULL,
    frame_order INTEGER NOT NULL,
    filename_slug TEXT NOT NULL,
    prompt_text TEXT NOT NULL,
    outfit_override TEXT,
    FOREIGN KEY(story_id) REFERENCES claro3l.stories(id) ON DELETE CASCADE
);

-- 3. Insert our seed data for the "Dental Hygiene" routine
INSERT INTO claro3l.stories (routine_name, description)
VALUES ('Dental Hygiene', 'A 4-part cautionary tale about eating chocolate and getting a cavity, ending with brushing teeth.');

-- INSERT THE BRAND NEW, HIGHLY SIMPLIFIED GENERIC PROMPTS
-- We keep the prompt_text purely generic using placeholders: {character_description} and {active_outfit}
-- We specify 'wearing blue plaid pajamas without shoes or socks' as the outfit override for all frames.
INSERT INTO claro3l.story_prompts (story_id, frame_order, filename_slug, prompt_text, outfit_override) VALUES
(
    (SELECT id FROM claro3l.stories WHERE routine_name = 'Dental Hygiene'),
    1,
    '01_bad_habit',
    'A single minimalist 2D flat vector illustration of {character_description} {active_outfit}, eating a giant chocolate bar, with messy brown chocolate smeared around his mouth and visibly dirty teeth. He is pushing away a green toothbrush.',
    'wearing blue plaid pajamas without shoes or socks'
),
(
    (SELECT id FROM claro3l.stories WHERE routine_name = 'Dental Hygiene'),
    2,
    '02_discovery',
    'A single minimalist 2D flat vector illustration of {character_description} {active_outfit}, looking in a hand mirror, eyes wide in shock, pointing to a large, dark, decaying cavity on his tooth. Gross green "stinky" squiggly lines floating around his mouth.',
    'wearing blue plaid pajamas without shoes or socks'
),
(
    (SELECT id FROM claro3l.stories WHERE routine_name = 'Dental Hygiene'),
    3,
    '03_pain',
    'A single minimalist 2D flat vector illustration of {character_description} {active_outfit}, wincing in severe pain, clutching his visibly swollen red jaw with both hands, and opening his mouth wide. Exaggerated tears welling in his eyes. Dark, gloomy background with jagged red "pain" lines radiating from his cheek.',
    'wearing blue plaid pajamas without shoes or socks'
),
(
    (SELECT id FROM claro3l.stories WHERE routine_name = 'Dental Hygiene'),
    4,
    '04_resolution',
    'A single minimalist 2D flat vector illustration of {character_description} {active_outfit}, happily brushing his teeth with a green toothbrush, sparkling white teeth with bright white starburst "clean" symbols. Bright, sunny yellow background radiating warmth and happiness.',
    'wearing blue plaid pajamas without shoes or socks'
);