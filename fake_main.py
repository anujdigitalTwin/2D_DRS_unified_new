from utils.runDRSPipeline import run_drs_pipeline
output_video_path = run_drs_pipeline(
            input_video_path=fr"C:\Users\anuj\OneDrive\Desktop\15_12-25\CLIP_1.2.mp4",
            stump_img_path=fr"C:\Users\anuj\OneDrive\Desktop\15_12-25\CLIP_01.png",
            batsman_side=True,
            umpiresCall=0,
            reviewer=1
        )
print("[balltracking] output_path:", output_video_path, flush=True)