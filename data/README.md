# Data

`data/` is for **local** media only. Nothing here is committed except this file:
`.gitignore` excludes `data/*` and all common video container extensions.

Rules:

1. Never commit surveillance recordings, personal footage, or any clip whose
   redistribution rights are unclear.
2. Do not collect faces or license plates deliberately; the P1 pipeline only
   produces vehicle boxes and never crops, stores or recognises plates or faces.
3. Keep the source URL, license and attribution of every clip next to your local
   copy (or in your notes) so results stay reproducible.
4. Access RTSP streams only with written authorization from the camera owner.
   The tool refuses network streams unless `--allow-network-stream` is passed.

## Validation clip used for the P1 report

| Field | Value |
| --- | --- |
| File | `data/raw/gothenburg.ogv` (git-ignored) |
| Source | Wikimedia Commons, ["Changing lanes in Gothenburg ubt.ogv"](https://commons.wikimedia.org/wiki/File:Changing_lanes_in_Gothenburg_ubt.ogv) |
| Author | Wikimedia user Tsca (© 2009) |
| License | CC BY 3.0 - attribution required, redistribution permitted with credit |
| Retrieved | 2026-11-30 |
| Conditions | Daytime, dry road, fixed elevated camera, Swedish motorway, light traffic |
| Resolution / FPS / duration | 640x480, 30 fps, 34.6 s (1,038 frames) |

Download it locally (never commit it):

```bash
python - <<'PY'
import urllib.request
url = "https://upload.wikimedia.org/wikipedia/commons/0/0a/Changing_lanes_in_Gothenburg_ubt.ogv"
urllib.request.urlretrieve(url, "data/raw/gothenburg.ogv")
PY
```

The clip is used only to exercise the real pipeline. It has **no ground-truth
annotations**, so no Precision/Recall/MOTA/HOTA/IDF1 number is reported from it.

## Synthetic media

`tests/` generates synthetic clips at test time for pipeline mechanics. They
contain drawn rectangles and must never be used to claim detection accuracy.
