from typing import Optional, Dict, Any

from story.gemini_prompt_audit_and_enricher import PromptAuditor


class PromptAssembler:
    """
    Stitches style constraints, character descriptors, wardrobe properties,
    and narrative base prompts dynamically.
    """

    @staticmethod
    def compile_keyframe_prompt(
            keyframe_info: Dict[str, Any],
            character_info: Dict[str, Any],
            grammer: Dict[str, Any],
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

        if keyframe_info['outfit_override']:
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

        # 4. Safe Template Injection
        try:
            keyframe_prompt = keyframe_info['enriched_flux_keyframe_image_prompt'].format(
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
            keyframe_prompt =  keyframe_info['enriched_flux_environment_rationale'] + keyframe_info['audited_prompt'].replace("{character_description}", char_desc) \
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
        # Clean up any accidental double spaces created by empty prefixes/suffixes
        final_positive = PromptAuditor.force_trigger_to_front(final_positive, character_info.get('trigger_word', ''))
        return " ".join(final_positive.split())

    @staticmethod
    def compile_generic_pose_prompt(
                keyframe_info: Dict[str, Any],
                app_style_info: Dict[str, Any]
        ) -> str:

        final_generic_pose_prompt = keyframe_info.get('enriched_flux_generic_pose_prompt', '') + app_style_info['style_prefix'] + app_style_info['style_suffix']
        return final_generic_pose_prompt