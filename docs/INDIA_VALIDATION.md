# India recognition and validation

The [India prompts](../models/india-environment-prompts.txt) cover household objects, children, toys, pets and livestock, narrow lanes, rickshaws, farm equipment, hospitals, hotel and hostel interiors, construction materials, waste and drains. These prompts extend the detector's candidate vocabulary.

| Setting | Coverage and validation data |
|---|---|
| Metro and urban streets | Score pedestrians, two-wheelers, auto-rickshaws, shared vehicles, crowded lanes, curb transitions and wet pavement. [India Driving Dataset](https://indiadrivingdata.org/) provides detection, segmentation and adverse-weather datasets with account-based access. |
| Small towns, villages and farms | Score unpaved lanes, gullies, open gutters, livestock, tractors, cyclists and loose materials. [SIDDI](https://iiits.ac.in/research/research-groups/edge-intelligence-and-distributed-systems-eids-lab/) covers rural and semi-urban traffic. Add consented forward-facing farm and narrow-lane recordings. |
| Road surface defects | Use [RDD2022 India](https://github.com/sekilab/RoadDamageDetector) for a pothole box detector pilot. Include grates, shadows, repaired patches and wet roads when measuring false alarms. [iWatchRoad](https://smlab.niser.ac.in/project/iwatchroad) provides a candidate external benchmark once overlap and usage terms have been checked. |
| Households | Cover charpais, buckets, utensils, toys, pets, rodents, furniture and clutter. [ORBIT-India](https://zenodo.org/records/12608444) covers 76 daily-use object instances for teachable recognition. Multi-object boxes and tracks need separately annotated household scenes. |
| Hospitals, hotels and hostels | Cover corridors, lifts, doors, stairs, trolleys, wheelchairs and waste bins. Include glass reflections, crowds and low light. Use consented local scenes in permitted areas and avoid identifiable patient data. |

Give each visible person, animal and object its own ground-truth ID, mask or box. Include crossings, partial occlusion, two bicycles side by side, an adult next to a child, and a toy next to a full-size object. Record misses, merges, false duplicates and ID switches separately. Mark unknown objects, and use independent measurements for hazard geometry. Hold out whole routes, buildings and capture sessions. Measure per-class and per-setting recall, false alarms, identity switches, distance error and warning latency before enabling guidance.

The app gives each detector instance a separate track ID. A single predicted box covering two objects is a detector miss that the tracker cannot split. Full occlusion or a missed observation can end an identity.

## Local pothole experiment

The CPU pilot fine-tunes YOLO11n for the D40 road damage box class on the original [RDD2022 release](https://doi.org/10.6084/m9.figshare.21431547.v1). Its small, balanced validation split holds out numeric filename blocks because route and site IDs are unavailable. The pilot checkpoint is for offline evaluation.

```powershell
.\.venv\Scripts\python -m training.india_potholes prepare .\tmp\india-rdd2022\RDD2022_India.zip .\tmp\india-rdd2022\pilot-data
.\.venv\Scripts\python -m training.india_potholes train .\tmp\india-rdd2022\pilot-data\data.yaml .\runs\india-potholes-pilot
.\.venv\Scripts\python -m training.compare_india_potholes .\tmp\india-rdd2022\pilot-data .\runs\india-potholes-pilot\weights\best.pt .\runs\india-potholes-comparison.json
```

The comparison reports one-to-one box matches at IoU 0.50, precision, recall, false alarms on negative images and inference time at three confidence thresholds. Keep raw images and checkpoints outside version control.

The four-epoch pilot used 192 training images and 96 validation images. The validation set contained 103 labeled potholes. At confidence 0.35, the pilot matched 4 boxes with 3 false positives, and the live prompt model matched none. The pilot matched 10 boxes at confidence 0.15 while producing 34 false positives. The best checkpoint's training-framework AP50 was 0.053 at 320-pixel input. These preliminary results support using the pilot for replay evaluation only.
