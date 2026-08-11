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

-- Insert your highly optimized educational vector style.
-- CRITICAL FIX: All negative words ("zero shading", "no textures") are removed from the suffix.
-- Replaced with pure positive assertions ("uniform solid color fills", "perfectly smooth surfaces").
INSERT INTO claro3l.app_styles (style_name, style_prefix, style_suffix, negative_prompt) VALUES (
    'Educational Vector FLUX',
    'Minimalist 2D flat vector illustration',
    'Thick black cel-shaded outlines. Restricted color palette of 4 flat colors, uniform solid color fills, perfectly smooth surfaces. Pure solid white background. High contrast, simple geometric shapes, cognitive multimedia coherence principle, educational illustration.',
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
    base_noun TEXT DEFAULT 'child',
    pronoun_subject TEXT DEFAULT 'they',
    pronoun_object TEXT DEFAULT 'them',
    pronoun_possessive TEXT DEFAULT 'their',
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

-- ================================================================================================================================================

-- 1. Create the parent 'stories' table
-- This holds the high-level routine information.
CREATE TABLE IF NOT EXISTS claro3l.stories(
    id INT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    routine_category TEXT NOT NULL,
    story_name TEXT NOT NULL,
    description TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (routine_category, story_name)
);

-- 2. CREATE SEPARATE KEYFRAME IMAGES ASSETS TABLE
-- This holds the individual keyframes mapped to a specific story.
CREATE TABLE IF NOT EXISTS claro3l.keyframes (
    id INT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    story_id INTEGER NOT NULL,
    frame_order INTEGER NOT NULL,
    filename_slug TEXT NOT NULL,
    flux_generic_pose_prompt TEXT NOT NULL,
    flux_keyframe_image_prompt TEXT NOT NULL,    -- Semantically clearer than 'prompt_text'
    enriched_flux_environment_rationale TEXT DEFAULT NULL,
    enriched_flux_generic_pose_prompt TEXT NOT NULL,
    enriched_flux_keyframe_image_prompt TEXT NOT NULL,
    audited_image_a_prompt TEXT NOT NULL,
    audited_image_b_prompt TEXT,
    audited BOOL DEFAULT FALSE,
    outfit_override TEXT DEFAULT NULL,
    status_id INTEGER NOT NULL DEFAULT 1,
    r2_fal_flux_generic_image_url TEXT DEFAULT NULL,
    r2_fal_flux_keyframe_image_url TEXT DEFAULT NULL,
    r2_leonardo_keyframe_image_a_url TEXT DEFAULT NULL,
    r2_leonardo_keyframe_image_b_url TEXT DEFAULT NULL,
    FOREIGN KEY(story_id) REFERENCES claro3l.stories(id) ON DELETE CASCADE,
    FOREIGN KEY(status_id) REFERENCES claro3l.job_statuses(id) ON DELETE RESTRICT,
    UNIQUE (story_id, frame_order, filename_slug, flux_keyframe_image_prompt)
);

-- ==========================================
-- 4. CREATE STATIC STATUS TABLE
-- ==========================================
CREATE TABLE IF NOT EXISTS claro3l.job_statuses (
    id INT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    status_name TEXT NOT NULL UNIQUE
);

-- Seed the exact states required by your phase2 and phase3 workers
INSERT INTO claro3l.job_statuses (status_name) VALUES
('pending'),       -- ID 1: Ready to be picked up by Fal.ai
('processing'),    -- ID 2: Locked by a worker to prevent duplicate generation
('image_ready'),   -- ID 3: Anchor image generated, waiting for video worker
('video_ready'),   -- ID 4: Video generation complete, sequence finalized
('failed');        -- ID 5: API timeout or crash, requires manual intervention

-- ==========================================
-- 5. CREATE SEPARATE VIDEO ASSETS TABLE
-- ==========================================
CREATE TABLE IF NOT EXISTS claro3l.videos (
    id INT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    keyframe_id INTEGER NOT NULL,  -- Removed UNIQUE to make it 1:Many
    motion_prompt TEXT NOT NULL,
    r2_minimax_video_url TEXT DEFAULT NULL,
    r2_leonardo_video_url TEXT DEFAULT NULL,
    status_id INTEGER NOT NULL DEFAULT 1, -- Automatically defaults every new row to 'pending'
    FOREIGN KEY(status_id) REFERENCES claro3l.job_statuses(id) ON DELETE RESTRICT,
    FOREIGN KEY(keyframe_id) REFERENCES claro3l.keyframes(id) ON DELETE CASCADE
);

-- ================================================================================================================================================

-- 2. Update Milo's grammatical rules
UPDATE claro3l.character_config
SET base_noun = 'boy',
    pronoun_subject = 'he',
    pronoun_object = 'him',
    pronoun_possessive = 'his'
WHERE character_name = 'Milo';

-- 3. Update Ivy's grammatical rules
UPDATE claro3l.character_config
SET base_noun = 'girl',
    pronoun_subject = 'she',
    pronoun_object = 'her',
    pronoun_possessive = 'her'
WHERE character_name = 'Ivy';

-- ================================================================================================================================================
-- 1. Create the Wardrobe Mapping Table
CREATE TABLE IF NOT EXISTS claro3l.character_wardrobes (
    id INT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    character_id INT NOT NULL,
    wardrobe_context TEXT NOT NULL,
    outfit_prompt TEXT NOT NULL,
    FOREIGN KEY (character_id) REFERENCES claro3l.character_config(id) ON DELETE CASCADE,
    UNIQUE (character_id, wardrobe_context)
);

-- 2. Seed the 'sleepwear' context using dynamic ID resolution
-- This safely skips characters that don't exist in the config table yet instead of crashing
INSERT INTO claro3l.character_wardrobes (character_id, wardrobe_context, outfit_prompt)
SELECT id, 'sleepwear', 'wearing blue plaid pajamas without shoes or socks'
FROM claro3l.character_config WHERE character_name = 'Milo'
UNION ALL
SELECT id, 'sportswear', 'wearing a neon green sports t-shirt and black athletic shorts'
FROM claro3l.character_config WHERE character_name = 'Milo'
UNION ALL
SELECT id, 'sleepwear', 'wearing a soft pink nightgown with ruffled sleeves and bare feet'
FROM claro3l.character_config WHERE character_name = 'Ivy'
UNION ALL
SELECT id, 'sportswear', 'wearing a bright purple athletic tank top, black yoga pants, and pink running shoes'
FROM claro3l.character_config WHERE character_name = 'Ivy';
/*UNION ALL
SELECT id, 'sleepwear', 'wearing incredibly soft loose-fitting green cotton pajamas without tags or seams'
FROM claro3l.character_config WHERE character_name = 'Leo'
UNION ALL
SELECT id, 'sleepwear', 'wearing a comfortable purple sleep-shirt and soft cotton leggings'
FROM claro3l.character_config WHERE character_name = 'Zoe'
UNION ALL
SELECT id, 'sleepwear', 'wearing a bright yellow nightgown'
FROM claro3l.character_config WHERE character_name = 'Maya';*/
