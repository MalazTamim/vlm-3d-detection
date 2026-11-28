# vlm-3d-detection

**Open-vocabulary 3D object detection from six car cameras without any camera calibration.**
A vision-language model (Qwen3-VL-4B) finds objects described in free text in each image; a feed-forward geometry
model (DVGT-2) turns the six raw images into metric 3D points; each 2D box is lifted to a 3D box from the points it
covers. No intrinsics, no extrinsics, no LiDAR, no 3D training. Evaluated on nuScenes-mini, where calibration is used
only by the evaluator.

![nuScenes scene-0916: the six cameras with Qwen3-VL's 2D boxes (left) and the bird's-eye view of DVGT-2's points with the lifted 3D boxes (right; dashed: ground truth, drawn only)](assets/scene-0916.gif)

Everything is zero-shot: no 3D labels, no training and no calibration, just two pretrained models and about 1,300
lines of Python. The repo shows:
- what it takes to get dependable structured output from a small VLM: format control, loop detection, confidence
  from token probabilities, and targeted retries;
- a measured breakdown of where 3D accuracy is gained and lost.

## Open vocabulary

The class list is just text in the prompt. In the roadworks scene below, the queries are *orange water barrier,
traffic cone, white van, box truck, excavator, street lamp, tree, bus stop*. None of them is a nuScenes class as
phrased, yet the lifted "orange water barrier" boxes line up with nuScenes' (dashed) barrier annotations.

![nuScenes scene-0061 with free-text queries](assets/scene-0061.gif)

```bash
python scripts/detect_2d.py --scenes scene-0061 --out cache/ov-0061 \
    --classes "orange water barrier,traffic cone,white van,box truck,excavator,street lamp,tree,bus stop"
python scripts/lift_3d.py --dets cache/ov-0061 --out outputs/ov-0061 --scale 0.93 --amodal
python scripts/render.py --scene scene-0061 --boxes outputs/ov-0061/boxes_ego.json --dets cache/ov-0061 \
    --scale 0.93 --classes "orange water barrier,traffic cone,white van,box truck,excavator,street lamp,tree,bus stop"
```

Attribute queries work less well. In a crosswalk scene (scene-0553), *person with a suitcase* returns 316 boxes over
41 keyframes (the projected ground truth has 488 pedestrian boxes), although only a few people there carry luggage.
The 4B model grounds the noun and largely ignores the attribute.

## How it works

| Stage | What | Script |
|---|---|---|
| 1. Geometry | DVGT-2 maps the six images of a keyframe to a metric pointmap per pixel, in the ego frame (run once, cached). | `scripts/cache_dvgt.py` |
| 2. 2D boxes | Qwen3-VL-4B is prompted per camera for a JSON list of `{bbox_2d, label}`. The answer is parsed, cleaned and scored (see *VLM engineering*). | `scripts/detect_2d.py` |
| 3. Lifting | The pointmap pixels inside each box are filtered (confidence, depth edges, ground plane by RANSAC), clustered with DBSCAN, and the central cluster gives a BEV rectangle and a height. Optionally the box is completed to its class's typical size, keeping the faces that the camera sees (`--amodal`). Cameras are merged with BEV NMS. | `scripts/lift_3d.py` |
| 4. Evaluation | nuScenes devkit, after moving the ego-frame boxes to the global frame with the GT ego pose. | `scripts/evaluate.py` |

## VLM engineering

Most of the work went into getting reliable boxes out of a small VLM with greedy decoding.

- **Coordinates.** Qwen3-VL answers in coordinates relative to the image, scaled to 0-1000 (Qwen2.5-VL used absolute
  pixels of the resized input). Getting this wrong gives plausible-looking but shifted boxes, so the first thing
  `detect_2d.py --vis` does is draw them.
- **Output format.** On driving images Qwen3-VL often switches to its 9-number 3D-box format. The cookbook's
  grounding prompt did so on 8 of 18 test images. Spelling out "exactly four numbers: top-left and bottom-right
  corner" brought that to 1 of 18 (`ov3d/vlm.py`, `PROMPT`).
- **Degenerate continuations.** With greedy decoding the model lists the real objects first and then falls into a loop:
  it repeats an earlier box (also under the next label of the class list), emits a row of identical boxes, or walks a
  "staircase" of boxes that move by a constant step (along a lane marking, for instance). `bad_start()` detects these
  patterns while parsing, and a `StoppingCriteria` applies it during generation, so the answer is cut where it goes
  wrong instead of generating up to the token limit. Adding the staircase rule changed 180 of 2,424 camera images and
  removed 1,188 of 10,966 boxes, without changing mAP: they were junk.
- **Off-format retries.** About 4.5% of the camera images still come back in the 3D format from the first box.
  These answers contain no 2D box at all. Four retries were compared on 90 empty answers:
  1. Prompting per class group: 10× slower and many false positives.
  2. Prefilling `[{"bbox_2d": [`: this invents a box on 22 of 24 empty images.
  3. The horizontally mirrored image.
  4. Sampling at T=0.7.

  The pipeline uses mirroring first and sampling second (`--retry`). On all of nuScenes-mini this recovers boxes for
  76 of the 111 off-format images (65 by mirroring, 11 by sampling). Camera images that contain objects but get no
  box fall from 177 to 103. A plain `[]` is left alone: on nuScenes-mini it is correct for 220 of 288 such images.
- **Confidence.** The VLM gives no score, but mAP needs a ranking. Each box is scored by the mean token probability
  of its JSON object, read from the generation logits (computed step by step: stacking them needs > 5 GB).
- **Practicalities.** Batched generation over the six cameras with left padding; fp16 on pre-Ampere GPUs, where
  bf16 is emulated and slow.

## Results

nuScenes-mini, all 10 scenes (404 keyframes). There are no velocities or attributes, so NDS is only indicative.

| | mAP | NDS | mATE | mASE |
|---|---|---|---|---|
| Zero-shot | 0.040 | 0.089 | 1.05 | 0.80 |
| + one global scale for DVGT-2 (0.93, measured against LiDAR) | 0.042 | 0.090 | 0.99 | 0.81 |
| + boxes completed to class prior sizes (`--amodal`) | 0.041 | 0.099 | 0.98 | 0.65 |
| + off-format retries (`--retry`) | **0.044** | **0.107** | 0.96 | 0.59 |
| *Diagnostics: perfect 2D boxes (GT projected into the images)* | | | | |
| Perfect 2D boxes, same lifting | 0.139 | 0.162 | 0.91 | 0.42 |
| Perfect 2D boxes, only pixels with a LiDAR return: DVGT-2 depth | 0.106 | 0.128 | 0.81 | 0.82 |
| Perfect 2D boxes, only pixels with a LiDAR return: LiDAR depth | 0.159 | 0.164 | 0.80 | 0.85 |

Together the three engineering steps raise mAP by 11% and NDS by 21% over the plain zero-shot pipeline, with no
training.

The two LiDAR-pixel rows use DVGT-2's raw scale, no box completion and no depth-edge filter (it needs dense
neighbours); they differ only in where the depth comes from. The class priors are nuScenes training-set mean sizes
(mmdetection3d's anchors), a dataset prior rather than calibration. The 0.93 scale is the only number that came from
LiDAR (`scripts/check_geometry.py`).

**2D detection on its own** (`scripts/eval_2d.py`, against the GT boxes projected into each camera, IoU 0.5):

| | car | truck | bus | pedestrian | motorcycle | traffic cone | barrier | mean (10) |
|---|---|---|---|---|---|---|---|---|
| AP | 0.31 | 0.16 | 0.37 | 0.07 | 0.12 | 0.03 | 0.01 | 0.11 |
| Recall | 0.42 | 0.34 | 0.50 | 0.16 | 0.23 | 0.07 | 0.02 | |

## What limits accuracy

1. **The 2D detector misses most small objects.** Recall is 42% for cars but 16% for pedestrians and 2-7% for cones
   and barriers. Qwen3-VL-4B tends to list the prominent objects and stop. This is the largest gap: with perfect 2D
   boxes the same 3D pipeline gets 3.1× the mAP.
2. **The lifting sees only visible surfaces.** A box fit to the points of the visible side of a car is too small, and
   its centre is too close to the camera. Completing the box to the class's typical size halves the size error
   (mASE 0.80 → 0.42 with perfect 2D boxes), but it barely moves AP. AP is measured by centre distance (0.5-4 m), and
   centres are dominated by the next point.
3. **Monocular-style depth noise.** DVGT-2's depth at the same pixel is off by about 10% of the range (0.7 m at
   0-10 m, 2.4 m at 20-30 m), and its metric scale is 4-9% too large on nuScenes. At 20 m that alone exceeds the
   tightest AP thresholds: with DVGT-2 depth, AP at 0.5 m is 0.004 even with perfect 2D boxes (0.062 with LiDAR
   depth).
4. **The lifting heuristic itself.** With LiDAR depth at the same pixels and perfect 2D boxes, mAP reaches
   0.159. Clustering points inside a 2D box mixes in background and neighbouring objects, so a learned lifting head
   is the natural next step.

## Running it

```bash
conda create -n ov3d python=3.11 && conda activate ov3d
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

ln -s /path/to/nuscenes/mini data/nuscenes-mini      # v1.0-mini
git clone https://github.com/wzzheng/DVGT ~/DVGT      # + its env; weights from huggingface.co/RainyNight/DVGT-2

python scripts/cache_dvgt.py --ckpt ~/DVGT/dvgt2.pt                       # in DVGT's env; 13.8 GB of GPU memory
python scripts/detect_2d.py --max-samples 2 --vis 2                       # look at cache/qwen3vl-4b/vis/ first
python scripts/detect_2d.py --retry                                       # 24 GB GPU is enough
python scripts/lift_3d.py --dets cache/qwen3vl-4b --out outputs/run --scale 0.93 --amodal   # CPU
python scripts/evaluate.py --boxes outputs/run/boxes_ego.json --eval-set mini
python scripts/render.py --scene scene-0916 --boxes outputs/run/boxes_ego.json --scale 0.93  # needs ffmpeg

# diagnostics
python scripts/check_geometry.py                     # DVGT-2 vs LiDAR, pixel by pixel
python scripts/oracle_2d.py                          # perfect 2D boxes -> cache/oracle2d
python scripts/eval_2d.py --dets cache/qwen3vl-4b    # 2D AP against them
python scripts/geom_ablation.py                      # perfect 2D boxes lifted with DVGT-2 vs LiDAR depth
```

## Notes

- **Frames.** DVGT-2's points are in each keyframe's own ego frame (CAM_FRONT timestamp), scaled by 0.1 and in RDF
  axes; `ov3d/dvgt.py` undoes both. Boxes stay in that frame; only `scripts/evaluate.py` uses the GT ego pose, to
  hand the devkit global boxes.
- **Metrics.** Small splits lack some classes (mini_val has no trailer, construction vehicle or barrier), which caps
  the devkit's mAP; the evaluator also prints the mean over the classes present.
- **Licenses.** This code: Apache 2.0 ([LICENSE](LICENSE)). DVGT code: Apache 2.0; the DVGT-2
  weights state no license, so they are not redistributed here. Qwen3-VL: Apache 2.0. nuScenes: CC BY-NC-SA 4.0
  (images and anything derived from them, including the GIFs here, are non-commercial).
