from utils.runDRSPipeline import run_drs_pipeline
output_video_path = run_drs_pipeline(
            input_video_path=fr"C:\Digital twin\DRS-12-11-2025\2D-DRS\input\002.mp4",
            stump_img_path=fr"C:\Digital twin\DRS-12-11-2025\2D-DRS\input\002.jpg",
            batsman_side=True,
            umpiresCall=0,
            reviewer=1
        )
print("[balltracking] output_path:", output_video_path, flush=True)