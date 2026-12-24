# Detector weights

The first replay uses the official Ultralytics YOLO11 nano detection checkpoint. See the root README for the download command. The downloaded file on this workstation has SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`. Load weights only from trusted sources.

The local comparison also uses the [official YOLO26s checkpoint](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt), with SHA-256 `646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b`. Place it in this folder as `yolo26s.pt` and use `--weights models/yolo26s.pt` to select it.
