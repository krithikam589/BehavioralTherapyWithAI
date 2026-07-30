
-- 3. Update existing keyframes to use the generic context instead of the hardcoded string
UPDATE claro3l.keyframes
SET outfit_override = 'sleepwear'
WHERE outfit_override LIKE '%pajamas%';
UPDATE claro3l.keyframes
SET outfit_override = ''
WHERE outfit_override LIKE '%cyan blue%';
UPDATE claro3l.keyframes
SET outfit_override = 'sportswear'
WHERE outfit_override LIKE '%athletic%';
-- ================================================================================================================================================
-- 4. Automatically scrub the keyframes table to replace hardcoded male pronouns
-- Note: We use spaces around the words to avoid replacing substrings (e.g., 'he' inside 'the').
-- Explicitly define character classes ([Hh]) to bypass any case-insensitivity flag failures.
-- We drop the 'i' flag and rely solely on 'g' (global) replacement.
UPDATE claro3l.keyframes
SET image_prompt = REGEXP_REPLACE(
    REGEXP_REPLACE(
        REGEXP_REPLACE(
            REGEXP_REPLACE(image_prompt, '\y[Bb]oy\y', '{base_noun}', 'g'),
            '\y[Hh]e\y', '{pronoun_subject}', 'g'
        ),
        '\y[Hh]is\y', '{pronoun_possessive}', 'g'
    ),
    '\y[Hh]im\y', '{pronoun_object}', 'g'
);

-- Explicitly define character classes ([Hh]) to bypass any case-insensitivity flag failures.
-- We drop the 'i' flag and rely solely on 'g' (global) replacement.
UPDATE claro3l.videos
SET motion_prompt = REGEXP_REPLACE(
    REGEXP_REPLACE(
        REGEXP_REPLACE(
            REGEXP_REPLACE(motion_prompt, '\y[Bb]oy\y', '{base_noun}', 'g'),
            '\y[Hh]e\y', '{pronoun_subject}', 'g'
        ),
        '\y[Hh]is\y', '{pronoun_possessive}', 'g'
    ),
    '\y[Hh]im\y', '{pronoun_object}', 'g'
);

-- Scrub the female pronouns using the exact same explicit bracket notation
UPDATE claro3l.videos
SET motion_prompt = REGEXP_REPLACE(
    REGEXP_REPLACE(motion_prompt, '\y[Gg]irl\y', '{base_noun}', 'g'),
    '\y[Ss]he\y', '{pronoun_subject}', 'g'
);

-- 1. Create the PL/pgSQL Trigger Function
-- This function intercepts the incoming row data (NEW) and scrubs it.
-- We explicitly omit '\yher\y' to prevent the "him teeth" grammatical overlap bug.
CREATE OR REPLACE FUNCTION claro3l.normalize_motion_prompt()
RETURNS TRIGGER AS $$
BEGIN
    -- Scrub Male Pronouns (No overlap)
    NEW.motion_prompt := REGEXP_REPLACE(NEW.motion_prompt, '\yboy\y', '{base_noun}', 'gi');
    NEW.motion_prompt := REGEXP_REPLACE(NEW.motion_prompt, '\yhe\y', '{pronoun_subject}', 'gi');
    NEW.motion_prompt := REGEXP_REPLACE(NEW.motion_prompt, '\yhis\y', '{pronoun_possessive}', 'gi');
    NEW.motion_prompt := REGEXP_REPLACE(NEW.motion_prompt, '\yhim\y', '{pronoun_object}', 'gi');

    -- Scrub Female Pronouns (Safe words only)
    NEW.motion_prompt := REGEXP_REPLACE(NEW.motion_prompt, '\ygirl\y', '{base_noun}', 'gi');
    NEW.motion_prompt := REGEXP_REPLACE(NEW.motion_prompt, '\yshe\y', '{pronoun_subject}', 'gi');

    -- Note: '\yher\y' is intentionally excluded. Any CSV using "her" must be fixed
    -- manually in the CSV, or writers must be told to write using "his/him" as the baseline.

    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- 2. Attach the Trigger to the Videos Table
-- This ensures the function fires automatically before the data is actually saved.
DROP TRIGGER IF EXISTS trg_normalize_video_prompt ON claro3l.videos;

CREATE TRIGGER trg_normalize_video_prompt
BEFORE INSERT OR UPDATE ON claro3l.videos
FOR EACH ROW
EXECUTE FUNCTION claro3l.normalize_motion_prompt();


UPDATE claro3l.keyframes
SET image_prompt = REPLACE(
    image_prompt,
    'An illustration of  ',
    'An illustration of '
);

DROP TRIGGER IF EXISTS trg_normalize_video_prompt on claro3l.videos;
DROP FUNCTION IF EXISTS claro3l.normalize_motion_prompt;