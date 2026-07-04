-- Disable foreign key constraints during structural modifications
PRAGMA foreign_keys = OFF;

-- Clean up any orphaned temp tables from previous failed runs to prevent "table already exists" errors
DROP TABLE IF EXISTS action_prompts_new;

BEGIN TRANSACTION

-- 1. Create a pristine temporary table containing the multi-column unique constraint
CREATE TABLE action_prompts_new (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    character_id INTEGER,
    category TEXT NOT NULL,
    action_name TEXT NOT NULL,
    full_positive_prompt TEXT,
    generated_output_id TEXT DEFAULT '',
    image_exists BOOLEAN DEFAULT 0,
    FOREIGN KEY(character_id) REFERENCES character_configs(id),
    UNIQUE(character_id, category, action_name, full_positive_prompt)
);

-- 2. Copy the records while omitting the 'id' column to reset them starting from 1
INSERT OR IGNORE INTO action_prompts_new (character_id, category, action_name, full_positive_prompt, generated_output_id, image_exists)
SELECT character_id, category, action_name, full_positive_prompt, generated_output_id, image_exists
FROM action_prompts;

-- 3. Drop the structurally deficient legacy table
DROP TABLE action_prompts;

-- 4. Promote the new table into the active production namespace
ALTER TABLE action_prompts_new RENAME TO action_prompts;

COMMIT;
-- Re-enable foreign key constraints
PRAGMA foreign_keys = ON;
-- trigger word column
RAGMA foreign_keys = OFF;

-- Clean up any orphaned temp tables from previous failed runs to prevent "table already exists" errors
DROP TABLE IF EXISTS character_configs_new;



BEGIN TRANSACTION
