# Requirements

The current milestone accepts a local video, runs detection offline, associates each object with a camera-relative sector, speaks selected observations on request and exports replay evidence. English and thirds of the camera view are prototype choices. Wearing position and body orientation are unknown.

For evaluation, annotate when each relevant object enters view, its image sector and the interval in which mentioning it would be useful. Count missed events, incorrect sectors, late messages and unwanted repetitions. Report counts with denominators, by clip and class. Keep whole routes separate between tuning and evaluation.

Blueprint pages 6 and 55 propose a 95th-percentile latency of at most 500 ms and timely warnings for at least 95% of in-path hazards within 3 m. Evaluate those later on a named handset and measured course. Desktop replay gives neither distance ground truth nor handset latency.
