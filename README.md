# APEX

Track lanes from a live camera with OpenCV. The preview highlights possible forks, merges and adjacent lanes.

Install the dependencies in a Python virtual environment and start the preview.

```sh
python -m pip install -r requirements.txt
python scripts/live_lanes.py
```

Camera 0 defaults to an upside-down mount. Use `--camera 1` to select another device or `--rotation 0` for an upright camera.

Press **F** to rotate, **R** to realign or **Q** to quit.

Blue and red show the current lane boundaries. Amber marks a possible adjacent boundary. The preview includes estimates and cannot determine whether a lane change is safe.
