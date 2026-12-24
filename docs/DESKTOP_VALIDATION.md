# Desktop validation results

| Check | Result |
|---|---|
| Recorded review on this workstation | Reviewed `walk.mp4` end to end. The chair appeared in speech selection at 7.60 s. All six previously selected phrases were reproduced, including the known false umbrella label. |
| Recorded depth review | Estimated chair depth at 1.82 m and 1.80 m in two sampled frames of the same track. The clip has no tape measurements, so these results show pipeline behavior only. |
| Windows speech | The installed SAPI voice rendered a 5.82-second test WAV. Playback through the user's speakers and headphones remains a device check. |
| Desktop automated checks | Seven checks pass, including dark frames, stale frame suppression, source failure, image-relative descriptions, and separation of calibration and holdout recordings. |
| Local webcam probe | Camera index 0 was unavailable from this session. The app returned a camera error. A successful live camera session and actual audio latency remain open. |
| Reference depth | Median absolute error was 0.61 m across five comparable detection boxes in one registered TUM Kinect image. All five were overestimates. See the [benchmark procedure](DESKTOP_DEPTH.md). |

Use the [desktop trial checklist](DESKTOP_APP.md#validate-a-desktop-setup) for the physical checks. Test the actual mount and camera before using any torso-relative wording. The webcam path, failure handling under load, and participant experience still need a supervised trial.
