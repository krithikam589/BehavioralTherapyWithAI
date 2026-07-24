-- 1. Create a Pure Scalar Function
-- This holds the core logic and can be used anywhere (even in standard SELECT queries!)
-- IMMUTABLE tells Postgres this function will always return the same output for the same input, heavily optimizing it.
CREATE OR REPLACE FUNCTION claro3l.genericize_pronouns(prompt_text TEXT)
RETURNS TEXT AS $$
BEGIN
    IF prompt_text IS NULL THEN
        RETURN NULL;
    END IF;

    -- Scrub Male Pronouns (Using explicit brackets to catch capitalized sentence starters)
    -- Concatenating the string (||) blinds PyCharm's Java regex linter from throwing false positives
    prompt_text := REGEXP_REPLACE(prompt_text, '\y[Bb]oy' || '\y', '{base_noun}', 'g');
    prompt_text := REGEXP_REPLACE(prompt_text, '\y[Hh]e' || '\y', '{pronoun_subject}', 'g');
    prompt_text := REGEXP_REPLACE(prompt_text, '\y[Hh]is' || '\y', '{pronoun_possessive}', 'g');
    prompt_text := REGEXP_REPLACE(prompt_text, '\y[Hh]im' || '\y', '{pronoun_object}', 'g');

    -- Scrub Female Pronouns
    prompt_text := REGEXP_REPLACE(prompt_text, '\y[Gg]irl' || '\y', '{base_noun}', 'g');
    prompt_text := REGEXP_REPLACE(prompt_text, '\y[Ss]he' || '\y', '{pronoun_subject}', 'g');

    -- Note: '\yher\y' is intentionally excluded. Any CSV using "her" must be fixed
    -- manually in the CSV, or writers must be told to write using "his/him" as the baseline.
    RETURN prompt_text;
END;
$$ LANGUAGE plpgsql IMMUTABLE;


-- 2. Implement on the Videos Table
CREATE OR REPLACE FUNCTION claro3l.trg_normalize_video()
RETURNS TRIGGER AS $$
BEGIN
    -- Simply pass the specific column to the pure function
    NEW.motion_prompt := claro3l.genericize_pronouns(NEW.motion_prompt);
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_normalize_video_prompt ON claro3l.videos;
CREATE TRIGGER trg_normalize_video_prompt
BEFORE INSERT OR UPDATE ON claro3l.videos
FOR EACH ROW EXECUTE FUNCTION claro3l.trg_normalize_video();


-- 3. Implement on the Keyframes Table (Reusing the exact same logic)
CREATE OR REPLACE FUNCTION claro3l.trg_normalize_keyframe()
RETURNS TRIGGER AS $$
BEGIN
    -- You can easily scrub multiple columns in a single trigger now
    NEW.flux_keyframe_image_prompt := claro3l.genericize_pronouns(NEW.flux_keyframe_image_prompt);
    NEW.flux_generic_pose_prompt := claro3l.genericize_pronouns(NEW.flux_generic_pose_prompt);
    NEW.enriched_flux_keyframe_image_prompt := claro3l.genericize_pronouns(NEW.enriched_flux_keyframe_image_prompt);
    NEW.enriched_flux_generic_pose_prompt := claro3l.genericize_pronouns(NEW.enriched_flux_generic_pose_prompt);
    NEW.enriched_flux_environment_rationale := claro3l.genericize_pronouns(NEW.enriched_flux_environment_rationale);
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_normalize_keyframe_prompt ON claro3l.keyframes;
CREATE TRIGGER trg_normalize_keyframe_prompt
BEFORE INSERT OR UPDATE ON claro3l.keyframes
FOR EACH ROW EXECUTE FUNCTION claro3l.trg_normalize_keyframe();