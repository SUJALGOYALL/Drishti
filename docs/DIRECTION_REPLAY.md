# Compare a forward-facing mount with a standing pan

Choose one room with recognizable objects off to either side. A chair can work well. Record about 10 to 20 seconds per clip. Use an open area and keep the objects out of the walking path.

| Save in `clips/` | How to record | Expected narration |
|---|---|---|
| `forward-walk.mp4` | Secure the phone at chest height, centered and facing directly forward. Walk a short stretch and turn your whole body once. Note roughly when you turn and where the object is relative to you before and after. | A short direction tied to torso orientation, such as “Chair, ahead of you.” |
| `standing-pan.mp4` | Stand in the same area and keep your body facing one direction while you pan the phone left and right. Keep at least one of the same objects visible across the pan. | An object name such as “Chair.” |

Run the two replays from the repository root:

```powershell
.\.venv\Scripts\python -m prototype --video ".\clips\forward-walk.mp4" --direction-reference forward --speak
.\.venv\Scripts\python -m prototype --video ".\clips\standing-pan.mp4" --direction-reference none --speak
```

Review the original footage and then check the output captions and event logs. In the forward-facing run, check the direction of each announcement relative to your torso at that time. In the standing pan, check that the announcements omit directions while the terminal and review video still show the detections. Use the same route ID for both takes in the [replay evaluator](REPLAY_EVALUATION.md).

The selected mode applies to the entire clip. The forward-facing mode uses the mounting setup to interpret camera sectors as torso-relative. It has no measurement of torso heading, walking direction, or distance. Use the direction-free mode for handheld clips and recordings whose mount alignment is uncertain.
