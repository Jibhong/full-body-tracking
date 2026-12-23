1. run-render.bat
   Generates synthetic multi-camera dataset from Blender.
   - Render camera images (.png)
   - Save corresponding frame data (.npy)
   - Generate camera and 3D ground-truth information.
   
2. generate_points.py
   Runs the 2D pose estimation model on rendered images.
   - Detects 23 2D joints.
   - Saves keypoint coordinates.
   - Saves confidence scores.
   - Tracks valid detections.

3. dataset.py
   Prepares data for 3D training.
   - Loads 2D predictions.
   - Converts 2D coordinates into 3D world-space rays.
   - Loads camera geometry.
   - Centers 3D ground-truth joints around the pelvis.

4. train.py
   Trains MultiViewPoseNet.
   - Input: multi-view ray features.
   - Target: pelvis-centered 3D joints.
   - Saves best model checkpoint.

5. visualize
   Loads rendered images and model predictions to visualize 3D pose reconstruction.