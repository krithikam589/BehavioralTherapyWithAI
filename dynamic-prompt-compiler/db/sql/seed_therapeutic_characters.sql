-- We seed the complete therapeutic character lineup into the config database.
-- These values match our expanded strategic profiles, complete with custom LoRA triggers.
BEGIN TRANSACTION;

-- Insert Leo (The Sensory Sensitive)
INSERT OR IGNORE INTO character_config (character_name, trigger_word, core_physical, default_outfit, init_image_id)
VALUES (
    'Leo',
    'le0s0y',
    'a 6 year old boy with a soft face, short blonde hair, and noise-canceling headphones',
    'wearing a comfortable soft blue tagless t-shirt and loose cotton shorts',
    ''
);

-- Insert Sam (The Focus Tracker)
INSERT OR IGNORE INTO character_config (character_name, trigger_word, core_physical, default_outfit, init_image_id)
VALUES (
    'Sam',
    'sm0f0s',
    'a fast-moving 8 year old with bright green eyes and wild curly brown hair',
    'wearing a bright orange t-shirt and grey cargo pocket shorts',
    ''
);

-- Insert Zoe (The Non-Verbal Peer)
INSERT OR IGNORE INTO character_config (character_name, trigger_word, core_physical, default_outfit, init_image_id)
VALUES (
    'Zoe',
    'z0e0nv',
    'a 7 year old girl with straight black hair in pigtails, holding a visual schedule card',
    'wearing a soft purple tagless shirt and denim-look soft cotton leggings',
    ''
);

-- Insert Kai (The High-Energy Peer)
INSERT OR IGNORE INTO character_config (character_name, trigger_word, core_physical, default_outfit, init_image_id)
VALUES (
    'Kai',
    'k4i0eg',
    'a high-energy 9 year old boy with a bright athletic build and short athletic haircut',
    'wearing a neon green sports t-shirt and black athletic shorts',
    ''
);

COMMIT;