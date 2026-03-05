====================================================
# task 0 motion trim
# problem statement : given a video of 20 seconds of a cricket match, zoomed in on the pitch, where the camera is in the front, looking in a top down manner at the 
# pitch
# devise an algorithm to extract the bowling segment of the video from the clip
# i already have an algorithm which is working correctly right now, the code for it will be attached  
# but it is failing because yolo model is failing to detect the bowler
# i want to replace my fine tuned yolo model for the bowler class with a pre-trained yolo model 
# with the class "person"
# but there will be many persons in the scene(wicketkeeper, umpire, batsmen, bowler)
# how can i isolate the bowler, one thing we can be certain of is the fact that the centroid of the bowler's bounding box will start from the bottom of the screen(highest y value of the centroid in opencv)
# is there a way to track and ID the bowler, the rest of the logic remains the same
# ALGO
# pretrained YOLO person detector (class 0)
# pick the person whose bounding-box centroid has the largest y (closest to bottom of frame). That is your bowler candidate
# robust single-object tracker CSRT (?)
# track that candidate across frames and run your existing pose-based delivery check (delivery_pose_valid) on the tracked ROI each frame
# validate the candidate by simple trajectory filters: the centroid should move consistently upward (delta y negative) and the speed/consistency should look like an approach (thresholds). If the tracked object does not show upward motion for T frames, fall back to re-detect and re-choose the candidate ?

corner cases :
- when bowler is not in the frame, the BBox of umpire can be assigned as the bowler
- It is a 20 sec video and delivery is usually in the last few seconds, if the bowler is somewhere else in the frame before taking run up, the tracker might choose the wrong object to track. the bowler will still take a runup though, so he will come back to his original position
- when the bowler has not taken his position, he takes the ball while returning to the camera leading to a increase in y value 
- Bowler may start from just beside the umpire, without run up where umpire has max y value
- some sort of ingenious id re assignment is needed here
 


====================================================
# task 1.1 : verification on a lot of videos for fixing OOM
# rt-detr fix for large frames already, now we check
need to write a python program
parse thru all the folders in the subdirectory
these folders will contain .mp4 files 
if the length of the .mp4 file is 20 seconds or >= 18 seconds i want to copy the entire folder(in which the video is, the whole folder along with its contents) inside of /mnt/e2e-server-data/home/ubuntu/video_set 
(.venv) ubuntu@ip-10-0-23-226:/mnt/e2e-server-data/home/ubuntu/2D_DRS_unified_git/output$ls 
20260128122536_v4_modified  20260201122110_v4_modified  20260210173258_v4_modified  20260221071408_v4_modified  20260222075531_v4_modified  20260224091632_v4_modified
20260128123336_v4_modified  20260201124121_v4_modified  20260210173413_v4_modified  20260221073230_v4_modified  20260222101504_v4_modified  20260224102434_v4_modified
# task 1.2 
# 
========================================================================
# task 3 : 3d plotting
# collect these videos, with stump coordinates, for 3d projection
# download them, run on the already working repo in collab
# raw 3d, 
========================================================================
# task 2 : GRU Training 
# AWS details yash 
# our own camera + youtube data
# sagemaker training
# off the shelf model
# model as regression problem, GRU based infilling, any infilling method
# inpainter of tracknet, 
# feature engineering, -> 2d
# infilling 


# AWS details sparsh
# lambdas no GPU 
# no scale will cost 
# step function - had orchestration of ECS containers (pipeline flow)

=========================================================================
# task n : cricket brain 
shardha ground 14th league match information : 
3d tracking and integration 
=========================================================================

============================================================================
<!-- SOLUTIONS motion_trim6.py  -->
# CURRENT METHOD
1. trigger action -> wrist -> elbow -> shoulder
2. batsman and umpire supression 

# CURRENT METHOD FAILURE : CASES 
1. bowler repeats his action again 
2. batsman at bowling crease does something(while running between the wickets)
3. any other person performs the trigger action

# APPROACHES 
<!-- ########################################################################################### -->
#  METHOD 1
significant number of upward motion by the bowler's bbox (centroid of bbox continously decreasing due to opencv convention)
this behaviour starts almost from near fag end of the video(highest y value in opencv) 
combine mediapipe landmark logic of wrist > elbow > shoulder 
## FAILURE CASES : METHOD 1    
what if someone throws ball while being standstill or very less upward motion, if we perform thresholding here
Q) how will be make it robust against running batsman doing something
A) bowler's bbox will be exactly attached to the bottom of the screen if there is a runup but what if someone throws without runp
## how cric.ai deals with players without rununp
umpire is not visible in cric.ai's method, we need to eliminate the umpire 
what if the batsman or someone else performs bowling action ? 
this problem the batsman on bowling crease problem, any other player problem is solved because of POI + ROI solution   
## # possible failure cases method 2 cric.ai's method
bowling crease's batsman performs bowling action
someone in ROI performs trigger action
# how to solve the problem batsman/any other player performs this action 
assuming minimal runup, method 1 can id bowler(solving POI and ROI)
his bbox will always start from the bottom 
Q) face_back is needed ?
A) assuming minimal runup from the bottom of the screen, we dont need faceback 
Q) will faceback help ? how is it compared to method 1 
A) method 1 robust method for bowler id, given minimal runup

# pros of method 1 : parallel processing of frames 
potential speedup : this method can be parallelised somehow but then we will lose ability of tracking
further discussion about this is needed for this, runup bbox property can be exploited here 
no thresholding of velocity needed, motion is contigous framewise in the upward direction 
# CONS OF METHOD 1 
minimal runup required
bbox bottom boundary should be attached to the bottom boundary of frame

# METHOD 2 : utilising faceback  
this method involves face_back = true and trigger action performed by the person 
# possible failure cases method 2
a person performs the trigger action with face_back=True who is not the bowler
# METHOD 2 : pros 
speed ? if minimal runup is provided method_1 even handles the case of 
# how to make method 2 robust
identiy ROI in which trigger action will happen
this can be done in  2d, maybe relate to bounding box of the image, it is somewhere near 
this will be formulaic, discussion is needed
bowling crease's batsman, or any thing person should not do anything funny to avert this method 4 maybe applied 

# METHOD 3 : 
1. absolute best in theory LLM inference per frame, costlier method, last last bowling action frame is selected
2. batch processing with frame_idx parallelisation 

# METHOD 4 : 
ML Models for bowler ID
ML Models for players for non POI suppresion - 
1. Batsman(bowling/crease)
2. Umpire
3. Players on Field
Will entail data collection, time will be spent useless method
if bowler detection is robust we are aces
bowler going to deliver the ball, if this dataset can be created quickly our method can be very robust


# todo further 
1.  processing time ablation study for method, is this to be performed  further
2.  face_back
# how is drishti's code able to perform face_back
# if this is needed to be implemented at all

# face_back is needed, what if the bowler raises his
# if you cannot do this, you will have to ask the bowler to not raise his wrist above elbow, elbow above shoulder
# you will 


# method 1 SOP and algo details, corner cases
minimal runup
bowler cannot raise his hand before bowling when he is going towards the batsman/bowling crease/umpire, once the bowlers posterior chain is visible in the camera
and he is moving towards the stumps, he will have to bowl

=============================================================
post frames = 60(2x fps) assuming
first trigger action after contigous bbox from bottom boundary 
posterior chain points should be visible even if we do not have face_back functionality, otherwise the bowler might make an action with his hand
when the posterior chain is not visible, only his hand might move up 
after bowling the bowler should not raise his handup
the bowler should not pass from nearby the stump 
the bowler should can raise wrist above elbow, elbow above shoulder after bowling again(for this case we take the last instance of when - the first bbox while of persion has the y2 value as max y of the video to the comes up for atleast 3 frames and trigger action is performed) 
wicketkeeper and bowling crease batsman proof

# copy patent ? 

#################################################################
# GRU training 
# argument against inpainting
if tracknet variants cannot inpaint, we cannot inpaint
i'll try the supervised regression over sequential data training but its not worth to spend more than 8 hours on this
there is a fundamental mistake in the train dataset creation if tracknetv3/v4 cannot inpaint(the only other conclusion is modelling cricket ball tracjectory isnt possible), you cannot beat research labs 
with few days of R&D
better time investment on this dataset quality inspection, the dataset quality is good as per me, especially for tracknetv3
tracknetv4 has even bigger trainset and it has been verified, we can randomly take 100 videos for subjective study, it can prove that  
on sunday i will be spending time metacoach, i need something interesting to work on sunday
given the deadlines, i suggest spending time on camera footage capture, 3d, fallback methods

##############################################################
SOP Updation to srikar 
the lower end of the scene should be near 2nd stump,

Tasks :
0.  Observe videos provided by srikar, since motion_trim is being performed on the video with ROI
0.1 create the dataset
1.  makes changes to script for method 1 
2.  run the script on the videos provided by srikar
3.  if the method 1 assumption is wrong, implement method 2(face)back
3.1 obtain results on one single video
3.2 scp the dataset
4.  obtain results on the created test set 
5.  integrate method 1 
6. make SOP for srikar and send yash report 



# failure case
/mnt/e2e-server-data/home/ubuntu/2D_DRS_unified_git/output/20260228224617_v4_modified/annotated_delivery.mp4
/mnt/e2e-server-data/home/ubuntu/2D_DRS_unified_git/output/20260228230917_v4_modified/annotated_delivery.mp4

----------------
analyse all failure cases from yday
face_back = true implementation for robustness 

/mnt/e2e-server-data/home/ubuntu/2D_DRS_unified_git/output/
has a lot of subfolders
write a python script, to move all folders(and the content inside them) to /mnt/e2e-server-data/home/ubuntu/motion_trim_inputs/testing, testing folder is not inside motion_trim_inputs you will have to create it 
after you have moved all of these videos, create a zip file of the testing video

========================================================
method 5
1. trigger action - face_back && (wrist > elbow > shoulder) --> returns frame_idx
<!-- 2. frame_idx - 3, frame_idx - 2, frame_idx - 1 a point of interest(hip as of now), y of POI should be be continously increasing, if false check the previous frames -->
3. wrist acceleration exploitation
4. gradient computed on length of bbox
<!-- 2. wrist acceleration print -->
<!-- 2. ?? this is unclear -->
===========================================================================


these have to occur at the same instance 
For debugging information i want to - 
print all of these values for each frame aside of the bbox of each player  - 
1. trigger action - face_back && (wrist > elbow > shoulder)
only consider people who have face_back
2. positive gradient computed on the length of bbox
2.1 highest length
how will wrist acceleration be computed


=====================
1st case
stump is not suprressed , umpire's gradient was being calculated
after fixing it delivery frame wasnt detected, why 

2nd case 
gradient increased 2x, +32 then +30,  machine captured the last one(why), why was the absolute highest not captured 
run on each video

run and debug the video
if the motion_trim7 is implemented as correctly and the results are incorrect then the logic is wrong
what if there is a corner case in the logic,  

=========================
exploit pitch keypoints ?
right now the pipeline is cropping the video before we send it to motion_trim(we cannot do the reverse ie we cannot motion_trim the video and then perform ROI cropping, that is the last resort, although if it's robust we can do that, even if you can what will be the logic, for coming up with the logic you will have to watch a lot of videos)
umpire id = highest iou with lower stump bbox
atleast one of the keypoint on the feet of the bowler will point to 
