# V1.2 staged research design

The V1 clips and the sequence 26 extension are diagnostic history. Use only
publisher scenes 01 and 02 for V1.2 development. Screen on frames 1–24 per
scene. Confirm on frames 1–192 with 45 frames of pre-roll, then score frames
46–192. Compare the baseline and at most two permissively licensed screening
alternatives. Prefer increases in detection F1 and coverage of small and
occluded objects at an observed vision-stage rate of at least 15 FPS. Use the
longer development windows to choose the tracker, emphasizing IDF1 and
stationary observation coverage at bounded runtime. Break ties by development
event recall and vision-stage cost.

Freeze the chosen model, inference recipe, tracker, thresholds, scoring code
and policy before fetching the fresh physical scene 03, sequence 13 evening,
frames 1–192. Score the same pre-roll, use the same detection/reporting gates
and retain every difficult eligible target. The snapshot gives one local
independent diagnostic measurement and no municipal population estimate.

Detection uses class-agnostic vehicle IoU ≥ .50, with IoU ≥ .75 and size/visibility
slices reported separately. Model confidence is descriptive. Retain low-score
input for the tracker and compare independent tracker configurations on the
same detections. Temporal initialization and re-association may use history.
AST-VDE only receives tracks from actual current-frame observations, never
prediction-only boxes. Use the existing demo policy and review semantics.

For the local service check, compare the application baseline and the frozen
research candidate in baseline/candidate/candidate/baseline order. Both runs
use the same local authorized development recording, processing and preview
hooks and loopback status polling. The timing clip is a temporary MJPEG
derivative of the first development sequence, used only for service load.
The frozen candidate runs only in the research process.
