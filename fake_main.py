from utils.runDRSPipeline import run_drs_pipeline
output_video_path = run_drs_pipeline(
            input_video_path=fr"input/wf2_1.mp4",
            stump_img_path=fr"input/wf2_1.png",
            batsman_side=True,
            umpiresCall=1,
            # reviewer=1
        )
print("[balltracking] output_path:", output_video_path, flush=True)
