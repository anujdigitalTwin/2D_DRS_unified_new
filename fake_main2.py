from utils.runDRSPipeline import run_drs_pipeline
output_video_path = run_drs_pipeline(
            input_video_path=fr"/mnt/e2e-server-data/home/ubuntu/2D_DRS_unified_git/28feb/1.mp4",
            stump_img_path=fr"/mnt/e2e-server-data/home/ubuntu/2D_DRS_unified_git/28feb/1.png",
            batsman_side=True,
            umpiresCall=0,
            # reviewer=1
        )
print("[balltracking] output_path:", output_video_path, flush=True)
