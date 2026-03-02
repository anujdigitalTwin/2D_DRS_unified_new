from utils.runDRSPipeline import run_drs_pipeline
output_video_path = run_drs_pipeline(
            input_video_path=fr"/mnt/e2e-server-data/home/ubuntu/2D_DRS_unified_git/output/test_outputs/replay_20260228_201558_bfe5c0e6-17e6-44d2-82cc-47cc9eef17cb.mp4",
            stump_img_path=fr"/mnt/e2e-server-data/home/ubuntu/2D_DRS_unified_git/output/test_outputs/stump_input.png",
            batsman_side=True,
            umpiresCall=0,
            # reviewer=1
        )
print("[balltracking] output_path:", output_video_path, flush=True)
