import re
from typing import Optional, Dict, Any


class PromptAssembler:
    """
    Stitches style constraints, character descriptors, wardrobe properties,
    and narrative base prompts dynamically.
    """
    @staticmethod
    def remove_trigger_word(raw_prompt: str, trigger_word: str) -> str:
        """
        Leonardo.ai does not need trigger word
        """
        clean_trigger = trigger_word.strip()
        escaped_trigger = re.escape(clean_trigger)

        # 1. Remove all existing whole-word occurrences of the trigger word from the body
        # \b ensures we only match the exact token, not a partial string match
        cleaned_body = re.sub(rf"\b{escaped_trigger}\b", "", raw_prompt, flags=re.IGNORECASE)

        return f"{cleaned_body}"

    @staticmethod
    def force_trigger_to_front(raw_prompt: str, trigger_word: str) -> str:
        """
        Surgically cuts any accidental internal instances of the trigger word
        from a raw prompt string and prepends it strictly to index position zero.
        """
        if not raw_prompt or not trigger_word:
            return raw_prompt

        clean_trigger = trigger_word.strip()
        escaped_trigger = re.escape(clean_trigger)

        # 1. Remove all existing whole-word occurrences of the trigger word from the body
        # \b ensures we only match the exact token, not a partial string match
        cleaned_body = re.sub(rf"\b{escaped_trigger}\b", "", raw_prompt, flags=re.IGNORECASE)

        # 2. Clean up any resulting punctuation orphans (e.g., leading commas or double spaces)
        cleaned_body = re.sub(r"^[,.\s]+|[,.\s]+$", "", cleaned_body)
        cleaned_body = re.sub(r"\s+", " ", cleaned_body)

        # 3. Force the clean trigger word to absolute index position zero
        return f"{clean_trigger}, {cleaned_body}"

    @staticmethod
    def compile_keyframe_prompt(
            api_name: str,
            keyframe_info: Dict[str, Any],
            character_info: Dict[str, Any],
            grammer: Dict[str, Any],
            prompt_stage: str = "start",
            app_style_info: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Injects character identity, dynamic outfits, and grammatical pronouns
        into the raw database template.
        """
        # 1. Base Identity Resolution
        char_desc = f"{character_info.get('trigger_word', '')}, {character_info.get('core_physical', '')}".strip(", ")

        # 2. Contextual Wardrobe Logic
        active_outfit = character_info.get('default_outfit', '')

        if keyframe_info['outfit_override'] is not None:
            # Check if the override is a mapped semantic context (e.g., 'sleepwear')
            if character_info['resolved_wardrobe'] is not None:
                active_outfit = character_info['resolved_wardrobe']
            else:
                # Fallback: if it's a hardcoded literal text string, use it directly
                active_outfit = keyframe_info['outfit_override']

        # 3. Dynamic Grammatical Pronoun Resolution
        base_noun = grammer.get('base_noun', 'child')
        p_sub = grammer.get('pronoun_subject', 'they')
        p_obj = grammer.get('pronoun_object', 'them')
        p_pos = grammer.get('pronoun_possessive', 'their')

        selected_prompt = keyframe_info['audited_image_a_prompt'] if prompt_stage.__contains__("start") else \
        keyframe_info['audited_image_b_prompt']

        # 4. Safe Template Injection
        try:
            keyframe_prompt = selected_prompt.format(
                character_description=char_desc,
                active_outfit=active_outfit,
                base_noun=base_noun,
                pronoun_subject=p_sub,
                pronoun_object=p_obj,
                pronoun_possessive=p_pos
            )
        except KeyError as e:
            print(
                f"⚠️ Formatting Warning: Unmapped placeholder {e} in prompt. Falling back to explicit string replacement.")
            # Defensive fallback in case the database prompt uses slightly malformed brackets
            keyframe_prompt = ""
            if api_name == "fal.ai":
                keyframe_prompt =  keyframe_info['enriched_flux_environment_rationale']

            keyframe_prompt =  keyframe_prompt + selected_prompt.replace("{character_description}", char_desc) \
                .replace("{active_outfit}", active_outfit) \
                .replace("{base_noun}", base_noun) \
                .replace("{pronoun_subject}", p_sub) \
                .replace("{pronoun_possessive}", p_pos) \
                .replace("{pronoun_object}", p_obj)

        # 5. Global Style Wrapping
        if app_style_info is not None:
            final_positive = f"{app_style_info['style_prefix']} {keyframe_prompt} {app_style_info['style_suffix']}".strip()
        else:
            final_positive = keyframe_prompt

        if api_name == "fal.ai" :
            # Clean up any accidental double spaces created by empty prefixes/suffixes
            final_positive = PromptAssembler.force_trigger_to_front(final_positive, character_info.get('trigger_word', ''))
        else:
            PromptAssembler.remove_trigger_word(final_positive, character_info.get('trigger_word', ''))
        return " ".join(final_positive.split())

    @staticmethod
    def compile_generic_pose_prompt(
                keyframe_info: Dict[str, Any],
                app_style_info: Dict[str, Any]
        ) -> str:

        final_generic_pose_prompt = keyframe_info.get('enriched_flux_generic_pose_prompt', '') + app_style_info['style_prefix'] + app_style_info['style_suffix']
        return final_generic_pose_prompt