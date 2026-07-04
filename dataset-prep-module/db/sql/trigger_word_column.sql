
-- trigger word column
PRAGMA foreign_keys = OFF;

BEGIN transaction

ALTER TABLE character_configs add column trigger_word TEXT;

COMMIT;
-- Re-enable foreign key constraints
PRAGMA foreign_keys = ON;


PRAGMA table_info(action_prompts);
PRAGMA table_info(character_configs);



