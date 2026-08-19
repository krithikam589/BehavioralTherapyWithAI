import asyncio
from client_api.replicate_pipeline_client import ReplicatePipelineClient

async def run_sample_dual_guidance_step():
    async with ReplicatePipelineClient() as client:
        # Step 1: Generate Fast Structural Pose (FLUX Schnell)
        action = "leaning over a white bathroom sink, spitting water into the drain"
        pose_url = await client.generate_structural_dummy(
            action_description=action,
            filename_slug="milo_sink_spit_pose"
        )

        if not pose_url:
            print("❌ Pipeline halted at Step 1.")
            return

        # Step 2: Render Character Master Keyframe (ControlNet Depth + Milo LoRA)
        milo_prompt = (
            "TOK_milo_v1 boy, wearing navy blue short-sleeve shirt and grey shorts, "
            "leaning forward over a white pedestal sink, spitting a clean stream of water into the drain. "
            "Flat 2D vector graphic illustration, clean line art."
        )
        lora_r2_key = "loras/milo-flux-lora_flux_v1.safetensors"

        keyframe_url = await client.generate_controlnet_keyframe(
            prompt=milo_prompt,
            control_image_url=pose_url,
            r2_lora_key=lora_r2_key,
            output_filename_slug="milo_sink_spit_frame_b",
            control_type="depth",
            control_strength=0.80,
            lora_scale=0.90
        )

        print(f"🏁 Keyframe generation complete: {keyframe_url}")

if __name__ == "__main__":
    asyncio.run(run_sample_dual_guidance_step())