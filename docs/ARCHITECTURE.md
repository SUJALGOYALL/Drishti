# Architecture

OpenCV decodes each frame. The detector returns a class, pixel bounds and score. YOLO scores and HOG margins have different scales. Sparse optical flow estimates the dominant shift between adjacent video frames. The tracker uses that shift to align earlier boxes before matching by class and overlap. Matches require at least 0.25 intersection over union and a track seen within the last 0.7 seconds. Each track can match one box per sample.

After a track appears in two consecutive samples, it qualifies for one announcement using its current camera sector. A change of sector keeps the same eligibility and announcement history while the ID is active. Chairs, benches, couches and dining tables take priority over routine descriptions. Within each group, the narrator prefers a central detection, then the largest image area. It allows at least 1.5 seconds between any two phrases and at least two seconds between phrases in the same group.

An object can receive a fresh ID after a longer absence, a sharp camera turn, or a label change. Overlapping objects of the same class can swap IDs. The image shift is an estimate in pixels for matching boxes. Motion of the camera, movement within the scene and changes in depth can all affect it.

The CLI writes all sampled detections with camera-relative sectors, including those that did not trigger speech. The selected direction reference changes the announcement wording. Camera mode uses image sectors. Forward mode interprets those sectors against a confirmed torso mount. Direction-free mode omits the spoken sector and records it as unknown. Windows SAPI can read the selected phrases synchronously during replay.

The optional indoor metric model estimates a depth map on the same sampled frame as object detection. The report summarizes the inner box depth in optical-axis meters and records why an estimate was omitted. Depth is available for visual inspection and comparison with reference measurements.

The eventual phone design adds timestamped sensor pose, object tracks, validated depth estimates, rule-based warnings, interruptible speech and camera health monitoring. Optional scene descriptions read a recent snapshot and have lower audio priority. The Python prototype supplies recorded examples against which the Android port can be compared.
