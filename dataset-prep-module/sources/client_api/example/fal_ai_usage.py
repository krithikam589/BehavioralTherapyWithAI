import asyncio
import psycopg
from client_api.fal_ai_flux_pipeline_client import FalPipelineClient
from db.common_db_utils import CommonDBUtils


async def process_batch_job():
    db_uri = CommonDBUtils().get_db_uri()

    async with await psycopg.AsyncConnection.connect(db_uri) as conn:
        async with FalPipelineClient() as fal_client_instance:
            # Example: Running ControlNet Keyframe Generation
            pose_prompt = "A child leaning over a white sink with hands on rim, flat vector style."
            milo_prompt = (
                "TOK_milo_v1 boy, wearing navy blue short-sleeve shirt and grey shorts, "
                "leaning over a white pedestal sink, spitting water into the drain. Flat 2D vector style."
            )

            result_url = await fal_client_instance.generate_flux_controlnet_keyframe(
                job_id=42,
                generic_pose_prompt=pose_prompt,
                final_prompt=milo_prompt,
                r2_lora_key="loras/milo-flux-lora_flux_v1.safetensors",
                filename_slug="milo_sink_spit_keyframe_01",
                r2_folder="keyframes/batch_1",
                conn=conn
            )

            print(f"Resulting Keyframe R2 URL: {result_url}")


if __name__ == "__main__":
    asyncio.run(process_batch_job())