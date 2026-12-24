# Roadmap

| Milestone | Deliverable | Review before proceeding |
|---|---|---|
| Recorded replay (implemented) | Local detection, image sectors, captioned video, English speech and event logs | Review the demo output and record consented walking clips |
| Replay evaluation (evaluator implemented) | Reports by event, clip, class and route split | Score labeled walking clips and review missed, late and unwanted announcements |
| Narration priorities (implemented) | Give furniture priority over routine descriptions while limiting repeats | Compare against the original run and collect a separate walking clip for evaluation |
| Object tracking (implemented) | Replay track IDs and one announcement per active track | Compare repeats and identity changes on additional clips with crossings, camera turns and occlusion |
| Direction reference (replay modes implemented) | Compare forward-mounted descriptions and direction-free descriptions during handheld pans | Check a labeled pair of clips of the same room |
| Desktop depth (replay implemented) | Local metric model, per-object estimates, and a measurement evaluator | Compare against physical measurements before adding spoken distance |
| Live desktop (implemented) | Windows camera and video review, keyboard controls, speech and camera health feedback | Verify camera, audio and controlled-scene performance on the user's laptop |
| Calibrated spatial context (replay implemented) | Camera-relative relationships and optional calibrated point separations | Compare calibrated distance and scene details with labeled desktop recordings |
| AI scene narration (replay implemented) | Local language model for selecting observed facts, neural voice, and scene reports | Review spoken summaries and timing on labeled videos with users |
| Camera-view motion (replay implemented) | Estimate optical expansion, contraction and pan with a recorded timestamp | Measure errors on controlled forward, backward, turn and zoom recordings before inferring body motion |
| Outdoor road-user motion (replay evaluated) | Track pedestrian and vehicle IDs in head- and chest-camera clips and compare depth trends with stereo | Expand to labeled village roads, worksites and confirmed bus passes, and measure relative closing and world motion independently. [Outdoor motion results](OUTDOOR_MOTION.md) |
| Calibrated indoor scene reconstruction (current) | Register forward clips to LiDAR and camera pose, log object geometry, and compare sparse and dense mesh fusion. [Indoor reconstruction](INDOOR_RECONSTRUCTION.md) | Label missed instances, compare additional RGB-only models, and validate geometry on a calibrated chest-mounted desktop recording |
| Live capture and replay dashboard (experimental) | Use one scene record for the browser, narration, and local logs. Record camera input and measure replay and speech latency. [Dashboard guide](CAPTURE_DASHBOARD.md) | Test a measured route with the laptop camera. Measure depth error, tracking failures, timestamp accuracy, missed obstacles and end-to-end speech latency. |
| Live geometry dashboard (experimental) | Show webcam observations, estimated camera XYZ, pairwise offsets and a point view beside the camera feed | Measure lens, angle and pairwise error on a calibrated live desktop setup |
| Offline Android | Kotlin camera capture, on-device model, accessible controls, interruptible speech and failure reporting | Measure frame-to-audible-alert latency, battery and thermal behavior on the target phone |
| Broad indoor and outdoor coverage (mixed profile implemented) | Run mixed prompts for streets, buildings, everyday objects and transitions. Retain depth points outside named detections. [Mixed coverage prompts](../models/environment-coverage-prompts.txt) | Label missed objects by size, occlusion and scene. Check that broad prompts preserve correct indoor labels and evaluate additional discoveries from a separate prompt-free pass. |
| Ground and local hazards | Evaluate surface candidates in roads, sidewalks, construction areas and building transitions. [Evaluation prompts](../models/outdoor-evaluation-prompts.txt) | Verify obstacle and surface labels on held-out clips. Measure ground geometry, hazard recall and alert latency before using findings in live guidance. |
| India-specific recognition (data and pilot) | Expand prompts for Indian households, public buildings, farms and streets. Fine-tune a road damage pilot and maintain distinct IDs through crossings. [India validation plan](INDIA_VALIDATION.md) | Validate on unseen buildings and routes with per-instance labels, including overlapping people, animals and vehicles. |
| Richer interaction | Hindi phrasing and optional scene questions | Check comprehension, stale answers and interruption by urgent warnings |
| Supervised evaluation | Repeatable course, user feedback and documented limitations | Decide which capabilities have evidence for wider use |

## Next development prompts

1. Run the replay evaluator on annotated walking recordings. Review where each announcement was missed, late, in the wrong sector, or unsupported by the labels.
2. Compare track IDs and repeated announcements on additional clips with same-class objects and brief occlusions.
3. Given mount measurements and a calibrated recording, add distance estimates to the log, compare against measured distances and document failure cases.
