# Phase 2 Architecture & Gated Implementation Spec: Deterministic 16-Ball State Engine

> **Status:** Locked Architecture — Ready for Multi-Phase Implementation  
> **Builds On:** Phase 1 Signal-First Pilot (`docs/DIRECTION.md`, `config/matches.yaml`, `config/rubric.yaml`, `src/billard_analytics/`)  
> **Goal Alignment:** `README.md` — Objective, side-by-side, timestamp-auditable Morocco vs. Europe/UK International 8-Ball Pool benchmark  
> **Compute Target & Local-Machine Guardrail:** **Google Colab T4 GPU + Colab CPU** for all video, FFmpeg, frame extraction, and YOLO/CV workloads (`$0` paid AI APIs). **Never overload the local machine** (local GTX 950M 2 GB stays unused; local execution is strictly limited to code editing, sub-second pure-math/CSV `pytest` unit tests, and lightweight browser HTML tools).

---

## 1. Executive Purpose & Alignment With `README.md`

Phase 1 proved that a **`$0`-API**, offline-adjudicated YouTube workflow can produce reproducible, timestamp-verifiable pool analytics with high human rating consistency (`Cohen's κ = 1.000` across `33/33` blinded duplicate pairs in `tools/clip_reviewer.html`). However, Phase 1 also exposed the hard physical ceiling of **pixel-differencing kinematics**, **4:1 distorted planar homographies**, and **HUD-arrow-dependent segmentation**.

**Phase 2 Objective:** Replace pixel-differencing heuristics with a **geometry-accurate, occlusion-aware 16-ball state machine** running on **Google Colab T4 GPUs**, scaling the Morocco vs. Europe/UK International 8-Ball benchmark from 4 pilot matches to **20–50+ full matches** while delivering every core and supporting metric in `README.md`:

- **Core `README.md` Metrics:**
  1. **Rack & Dish (Break & Dish)** — per total legal breaks and per wet legal breaks.
  2. **Reverse Dish** — tagged with exact `balls_remaining_at_visit_start` and `had_ball_in_hand`.
  3. **Unforced Misses** — explicitly separated from intentional safeties, snookers, and two-way shots, and stratified by `Routine / Medium / Tough` to control for table/pocket tightness.
  4. **Shot Pace** — strictly stratified by verified shot-clock regime and safeguarded against TV cutaway survivorship bias.
- **Expanded Pro-Level Diagnostic Metrics (`README.md` *"Other useful metrics"*):**
  5. **Break Control Profile** — wet legal break %, dry break %, break foul %, and illegal-3pt / stalemate re-rack rates.
  6. **Open-Table 1-Visit Clearance % & Ball-in-Hand (BIH) Conversion %** — stratified by balls remaining (`1–3`, `4–5`, `6–8`) to isolate pure runout execution from break luck.
  7. **Safety Effectiveness %** — share of `Intentional Safeties / Snookers` that force an opponent miss, foul, or non-pot escape on the next visit.
  8. **8-Ball Clutch Conversion %** — potting percentage specifically when shooting at the frame-deciding 8-ball (`n_active_color == 0, n_black == 1`).
- **Operational Targets:**
  - **`>99%` community-proof event accuracy** (protected by 4 mathematical conservation invariants — zero silent pass-through on broken racks or misread scores).
  - **`~5–7 minutes` of human verification per full match** (~2.5–3.5 hours total expert review for a 30-match benchmark vs. 50–80 hours of manual logging).

---

## 2. Phase 1 Post-Mortem: Root Causes Eliminated by Phase 2 (Never Repeat)

Every failure mode below was measured directly in the 4-match Phase 1 pilot (`notebooks/02_kinematics_extract.ipynb`, `notebooks/03_export_review_clips.ipynb`, `notebooks/04_benchmark_report.ipynb` — `568` detected shots / `63` racks / `270` visits across `19,786s` / ~5.5 hours of footage):

1. **Severe Shot Under-Recall (Missing ~30–50% of Shots per Rack):**
   - `ma_weq4_masters_final`: `148` shots / `21` racks (**`7.0` shots/rack**); `uk_up_masters_2026_final`: `155` shots / `19` racks (**`8.2` shots/rack**); `ma_weq3_final`: `95` shots / `8` detected racks (**`8` breaks detected in 63 min**).
   - Real International 8-Ball racks average **~12–16+ shots/rack**. Frame-differencing missed soft positional touches, short rail rolls, and rapid runout shots lost inside post-occlusion/cut cooldowns (`post_transition_cooldown_sec = 0.60`).
2. **Soft Containing-Safety Blind Spot (Systematic Measurement Artifact):**
   - To suppress leaning-player false triggers, Phase 1 added a binary XOR displacement gate (`min_static_ball_disp_px = 350.0` for `visual_only` shots in `src/billard_analytics/kinematics.py`).
   - Soft containing safeties have **low 2–8 kHz acoustic crack** (`visual_only`) AND **small ball displacement**, causing the XOR gate to systematically delete real safeties (`0/17` containing safeties detected in Morocco vs. `10/24` in Europe/UK).
3. **HUD-Arrow & Single-Frame Tesseract Failure + False-Pot Queue Flooding:**
   - Moroccan WEQ scorebugs (`854×480`, `28×28 px` digits) have **no turn arrow**, leaving `breaker = NaN` on `29/29` Moroccan racks (`0` auto-attributed Rack & Dishes and Reverse Dishes).
   - Single-frame Tesseract dropped crisp fixed-font digits (even failing on a clean `28×28` `'0'` in `ma_weq3_final` and matching only `2/15` frames on `uk_up_series_gf_wr1`).
   - Ambiguous `ball_area_delta` (`NaN` on `25–70` shots/match) flooded `tools/clip_reviewer.html` with **`143/184` (`77.7%`)** non-turn-ending / mid-runout pots that had to be manually excluded via key `0`.
4. **4:1 Inverted Homography Aspect Ratio & Oblique 3D Sphere Distortion:**
   - All 4 broadcast cameras are **oblique end-on views (~22°–32° elevation)** looking down the table's long axis (`TL → TR` in `config/matches.yaml` is the ~1 m **far short rail**; `TL → BL` is the ~2 m **long rail**).
   - `compute_table_homography` in `src/billard_analytics/kinematics.py` mapped `TL → TR` (short rail) to `width = 640` and `TL → BL` (long rail) to `height = 320` — **inverting the 1:2 table aspect ratio by 4×** (`~6.5 px/cm` in X vs. `~1.6 px/cm` in Y), misplacing the middle pockets, stretching far-end spheres into 3–4× ellipses, and ignoring 3D sphere-center parallax ($z = R$ shifts warped centroids backward by $\Delta y = R \cot \theta \approx 2.1 R > 5\text{ cm}$).
5. **Rail-Lean Occlusion Censoring & UK Cutaway Survivorship Bias on `Shot #1` Pace:**
   - Players leaning over the bottom/side rail triggered `MainCamGate == OCCLUDED` (`occluded_frac > 0.05`), marking **`56%–68%` of Moroccan static-cam shots** as `timing_censored`.
   - On UK TV broadcasts, turn-switch cutaways left **only `n = 3` uncensored `Shot #1 of Visit` measurements across 34 racks** (vs. `49` in Morocco), introducing severe non-random survivorship bias on `Shot #1` walk-in pace (`Shot #2+` mid-runout rhythm remained well-powered: `n = 70` UK vs. `n = 42` Morocco).

### Phase 1 Assets Preserved & Reused Directly

| Phase 1 Asset | Location | Role in Phase 2 |
| :--- | :--- | :--- |
| **Cached 25fps CFR + 16k Mono WAV Media** | `/MyDrive/billard-analytics-cache/slices/` (`ingest.py`) | `19,786s` (~5.5h) of 0.0s-drift pilot media already cached on Drive — zero re-downloading. |
| **Table Corner Pixels, Cloth HSV & HUD Boxes** | `config/matches.yaml` | Existing 4-corner coordinates (`table_corners_px`), cloth HSV, HUD masks, and verified Moroccan 45s clock (`2,279` reads) reused directly with corrected `320×640` 1:2 mapping. |
| **Camera-Cut Gate & 2–8 kHz Audio Flux** | `MainCamGate` & `compute_impulsive_spectral_flux` (`kinematics.py`) | Reused to reject replays/cutaways (`NON_MAIN_CAM`) and count/snap acoustic cue strikes (`2–8 kHz` SNR) even across partial player rail-leans or short live cutaways. |
| **Locked Rubric & Offline Blinded Reviewer** | `config/rubric.yaml` + `tools/clip_reviewer.html` | Pre-registered 5-category tactical rubric + key-`0` triage, muted HUD-masked clips, proven intra-rater **`κ = 1.000`**. |
| **Blinded Bundler, CIs & Evidence Ledger** | `clips.py` & `stats.py` | 8–12s muted HUD-masked clip export, 15–20% duplicate injection, Wilson & cluster-bootstrap CIs, shot-clock guards, and clickable YouTube `?t=...s` ledger. |

---

## 3. Locked Phase 2 Architecture: Geometry-Accurate, Occlusion-Aware 16-Ball State Engine

Instead of guessing whether pixels moved enough to be a shot, Phase 2 detects 3D ball spheres on **unwarped native table crops**, projects their **parallax-corrected cloth contact footpoints** onto a **metric-true `320×640` (1:2) coordinate frame**, decodes **occlusion-aware 16-ball trajectories** via a rack-level Viterbi tracker, and attributes visits deterministically via **International 8-Ball rules + visit-parity back-propagation**.

```mermaid
flowchart TD
    A["Cached 25fps CFR Video + 16k WAV (Google Drive)"] --> B["Layer 1A: Fast 3fps FFmpeg/NVDEC Scan -> Unoccluded-Felt Calm Keyframes (>=0.45s) + 25fps/Audio Multi-Strike Counter"]
    B --> C["Layer 1B: Colab T4 GPU 1-Class Ball YOLO (imgsz=960 on Padded Native Crop) + Glare-Trimmed Lab Classifier + Parallax-Corrected 320x640 Projection"]
    C --> D["Layer 1C: Rack-Level 16-Ball Viterbi Belief Tracker (VISIBLE / OCCLUDED_BY_BALL / POTTED) + International 8-Ball State Machine"]
    D --> E["Layer 2: Plateau Digit Matcher + Deterministic Visit-Parity Back-Propagation + UK Turn-Arrow/Break-Order Cross-Check"]
    D --> F["Layer 3: Metric 320x640 Geometry Pre-Classifier (Snooker Raycast + True 6-Pocket Trajectory + Soft-Safety Features)"]
    E --> G["Layer 4: 4 Hardened Mathematical Conservation Invariants (Scoreboard/Rerack, Decoded Monotonicity, Visit Parity, Multi-Strike Sanity)"]
    F --> G
    G --> H{"All 4 Invariants Pass?"}
    H -- "Violation" --> I["Timestamped Exception Card (100% Human-Resolved; Blocks Report Entry)"]
    H -- "Clean" --> J["Layer 5: Human Quality Gate (~5-7 min/match: R&D/RD Strip Confirm + ~25-45 Clean Visit-End Clips in clip_reviewer.html)"]
    I --> J
    J --> K["Audited Telemetry + Expanded Pro Metrics + Inter-Rater Kappa + Clickable YouTube Ledger"]
```

---

### Layer 1 — Fast Calm-Keyframe Extractor, Native-Crop Ball Detector & Occlusion-Aware State Tracker

#### 1A. Fast Coarse Scan + Unoccluded-Felt Calm Keyframe Extractor + Multi-Strike Counter
1. **Two-Speed Decode (`< 45s` per 1-Hour Match on Colab):**
   - Coarse pass streams frames at **`3–4 fps` via `ffmpeg` / T4 NVDEC** (avoiding Phase 1's 33-minute Python `cv2.VideoCapture` CPU bottleneck) to run `MainCamGate` (`NON_MAIN_CAM` rejection) and identify calm table windows.
   - Fine `25 fps` decode runs **only** inside active transition intervals `[t_k, t_{k+1}]` to pinpoint exact `t_rest`, `t_strike`, and `t_settle`.
2. **Decoupling Ball Stillness From Player Rail-Lean (`>= 0.45s` Unoccluded Calm):**
   - Fast runout players (`Q25 ≈ 1.4s` between shots) stay leaned over a rail while balls come to rest, keeping `MainCamGate` in `OCCLUDED`.
   - Layer 1A emits a **settled keyframe `State[k]`** whenever `camera_state != NON_MAIN_CAM` and **all unoccluded felt pixels** (outside the border-connected player/cue silhouette mask) are quiescent for **`>= 0.45s`**, median-blending 3 calm frames to suppress compression noise. This prevents rapid runout shots from collapsing into a single transition.
3. **Acoustic + Kinetic Multi-Strike Counter Inside `[t_k, t_{k+1}]`:**
   - Every transition `[t_k, t_{k+1}]` counts `n_strikes` using SNR-gated `2–8 kHz` audio transients (`audio_snr_db > 6 dB`) paired with visual motion bursts (or live-cutaway audio strikes during short UK close-up cuts). If `n_strikes >= 2` occurs across a prolonged occlusion or TV cutaway without an intermediate keyframe, the transition is explicitly tagged `multi_shot_span = True` (`n_strikes` recorded) so shot counts and Layer 4 sanity checks never silently merge shots.

#### 1B. Native-Crop 1-Class `{ball}` YOLO (T4 GPU) + Glare-Trimmed Lab Classifier + `320×640` Parallax Correction
1. **Detect Before Warp (True Circles, Zero Homography Smear):**
   - Crop the **unwarped native camera frame** around `table_corners_px` with a **`+30 px` top/side safety margin** (so balls frozen to the far top cushion whose 3D tops extend above the inner cushion line are never clipped) and run a fine-tuned **1-class `{ball}` YOLOv8s / YOLO11s detector** (`imgsz = 960`, `NMS IoU = 0.50` to preserve touching balls spaced 1 diameter apart).
   - 1-class `{ball}` detection generalizes cleanly across cloth colors (`blue`, `green`, `grey`), resolutions (`854×480` and `1280×720`), and ball palettes.
2. **Glare-Trimmed CIE-Lab / Luminance Color Assignment:**
   - Overhead LED canopies create bright white specular spots on `11×11 px` far-table balls in `854×480` streams. Before classifying color, sample pixels inside the inner 65% of each ball circle, **discard the top 25% highest-luminance (`L*`) specular pixels**, and compute robust median `(L*, a*, b*)` + high/low `L*` contrast (to support striped balls when scaling).
   - Map detections into `{cue_white, group_a, group_b, eight_black}` using per-match palette config (`ball_set_palette: red_yellow | blue_yellow | spots_stripes` in `config/matches.yaml`, self-calibrated on the match's opening 15-ball rack) under **Hungarian cardinality bounds** (`n_cue <= 1, n_black <= 1, n_group_a <= 7, n_group_b <= 7`).
3. **3D Parallax Footpoint Correction & Metric-True `320×640` (1:2) Projection:**
   - Because a pool ball center sits at height $z = R$ ($25.4\text{ mm}$) above the cloth ($z = 0$), an oblique camera at elevation angle $\theta(y)$ projects the sphere center backward by $\Delta d = R \cot \theta$. Using the perspective foreshortening ratio derived directly from `table_corners_px` (known 7ft International playing surface $\approx 990\text{ mm} \times 1980\text{ mm}$), shift each 2D circle centroid downward along the camera ray to its **true cloth contact footpoint** before applying the planar homography.
   - Project onto a **metric-true `320×640` canonical top-down table** (`width = 320 px` short rail, `height = 640 px` long rail -> isotropic **`~3.1 mm/px` in both X and Y**; ball radius `R ≈ 8.2 px` everywhere; **exact 6 pocket mouths** at `(0,0), (320,0), (0,320), (320,320), (0,640), (320,640)`).

#### 1C. Rack-Level 16-Ball Viterbi Occlusion Tracker & International 8-Ball Transition Engine
1. **Solving Oblique Ball-Behind-Ball Occlusion (Viterbi Track States):**
   - In ~25° end-on views, a foreground ball temporarily hides a background ball (`6 -> 5 -> 6`). Raw per-frame counts must **never** directly emit pots.
   - Maintain 16 persistent ball tracks across each rack (`State[0..K]`) with discrete states `{VISIBLE, OCCLUDED_BY_BALL, OCCLUDED_BY_PLAYER, POTTED}`:
     - Each visible ball at `(x, y)` casts a deterministic **oblique occlusion shadow cone** behind it along the camera sightline (length proportional to $\cot \theta(y)$, width $2R$).
     - If a previously stationary ball at `(x_prev, y_prev)` vanishes solely when a foreground ball enters its sightline cone (or a player bridge mask covers `(x_prev, y_prev)`), Viterbi transitions that track to `OCCLUDED_*` rather than `POTTED`.
     - A track transitions irreversibly to `POTTED` only when it moved during the shot (or was struck near a pocket/rail) and remains absent with **no** occluding ball/player covering its last position on subsequent settled keyframes.
2. **Exact International 8-Ball Rules State Transitions (`State[k] -> State[k+1]`):**

| Decoded Transition (`State[k] -> State[k+1]`) | Event Emitted | International 8-Ball Edge Cases Handled |
| :--- | :--- | :--- |
| `Δcue_ball > 8 px` (~2.5 cm metric) OR audio-confirmed cue contact moving an object ball | **Confirmed Shot Trigger** (refine `t_strike` in `[t_k, t_{k+1}]`; record `n_strikes`) | Captures **2.5 cm soft containing safeties**; `0%` false triggers on stance abort (`Δcue_ball < 2 px`). |
| `n_object_balls` resets to `15` (`7A + 7B + 1 black`) in rack triangle | **Rack Start / Re-Rack** (`completed_frame` if `Δscore == +1`, else `illegal_3pt_rerack` or `stalemate_rerack`) | Handles **3-point break re-racks** (including accept/rerack options) AND **mid-rack tactical stalemate re-racks** (`Δscore == 0`). |
| Break shot (`Shot 1`) pots `>= 1` object ball (`table_state = OPEN_AFTER_BREAK`); if `8-ball` potted legally on break -> `n_black: 0 -> 1` | **Wet Break** (`eight_ball_on_break_respotted = True` if black respotted; group remains `OPEN`!) | Honors **Open Table after wet break** (breaker may pot Group A on break and legally claim Group B on Shot 2) and **no Golden Break**. |
| Post-break legal pot: `Δn_active < 0` and `cue_white` remains on table (even if `Δn_opponent < 0` simultaneously on a skill shot) | **Visit Continues (`ended_with_pot = True`)** (claims `ACTIVE_GROUP` if `OPEN_AFTER_BREAK`) | Supports **legal two-color skill shots** and multi-ball break/runout clearances. |
| Cue ball absent (`n_cue == 0`) at `State[k+1]` **OR** cue ball position at next shot's `t_strike - 0.2s` shifts `> 10 px` (~3.1 cm) from `State[k+1]` rest with `Δobject_balls == 0` | **Foul & Next-Visit `had_ball_in_hand = True`** | Catches **both** in-off scratches AND non-scratch fouls (wrong ball first, no cushion after contact, shot-clock foul). |
| Visit ends without frame win: `Δballs == 0` **OR** `cue_scratched` **OR** `only opponent color dropped` **OR** next visit has `had_ball_in_hand == True` | **Confirmed Non-Winning Visit End** -> routed to `tools/clip_reviewer.html` | Fixes Phase 1's `77.7%` false-pot clip waste **without** losing turn-ending misses that fluke an opponent ball in or scratch. |
| `n_black: 1 -> 0` on post-break shot + scoreboard `+1` | **Frame End** (`legal_8ball_win` if shooter's group was `0` and no scratch; else `early_or_foul_8ball_loss`) | Distinguishes clean 8-ball clearances from frame-losing 8-ball fouls. |

---

### Layer 2 — Plateau Scoreboard Reader & Deterministic Visit-Parity Attribution (Zero Turn-Arrow or ReID Fragility)

In Ultimate Pool and WEQ finals, players frequently wear **identical dark tournament polos or waistcoats**, and end-on cameras create extreme near-rail (backlit shoulders) vs. far-rail (tiny front-lit torso) appearance shifts that break naive `k=2` jersey clustering. Layer 2 solves player attribution **deterministically from game structure**:

1. **Multi-Second Plateau Digit Matcher (Scorebug + Shot Clock):**
   - Aggregate `score_left` and `score_right` ROI crops across `>= 3.0s` calm plateaus (`MAIN_CAM_CLEAR` / between-rack lulls) via temporal median compositing, upscale `4×` with bicubic/lanczos filtering, and classify digits with a **10-class template / lightweight CNN digit matcher** (calibrated per broadcast graphics package: UK Ultimate Pool & Moroccan WEQ) constrained by **monotonic `+1` Viterbi decoding** from `(0, 0)` to final match score.
   - Parse the **UK Ultimate Pool shot-clock ROI** alongside Morocco's verified `45s` clock ROI so every shot carries an empirically verified `shot_clock_regime` (e.g., `uk_up_30s` vs. `uk_up_15s_endgame` vs. `morocco_weq_45s`).
2. **Visit-Parity Back-Propagation Theorem (100% Turn-Arrow Independent):**
   - Under **International 8-Ball Rules**, fouls grant **1 visit with Ball-in-Hand** (never two consecutive visits). Therefore, within every completed rack of $V$ visits (`Visit 1, 2, ..., V`), **players strictly alternate on every visit boundary**.
   - Knowing `frame_winner` from the scoreboard increment (`Δscore_left == +1 -> players[0]`, `Δscore_right == +1 -> players[1]`):
     - If the frame ended via legal 8-ball pot (`n_active_group_before_shot == 0` and `n_cue_after == 1`), `player(Visit V) = frame_winner`.
     - If the frame ended via early-8 pot or 8-ball scratch (`n_active_group_before_shot > 0` or `n_cue_after == 0`), `player(Visit V) = opponent(frame_winner)`.
     - By strict parity, **every prior visit $v \in \{1, \dots, V\}$ in that rack is deterministically assigned**:
       $$\text{player}(\text{Visit } v) = \begin{cases} \text{player}(\text{Visit } V) & \text{if } (V - v) \bmod 2 = 0 \\ \text{opponent}(\text{player}(\text{Visit } V)) & \text{if } (V - v) \bmod 2 = 1 \end{cases}$$
     - Setting $v = 1$ yields **`breaker = player(Visit 1)`**, and inspecting Visit 1 / Visit 2 clearances yields exact **Rack & Dish** and **Reverse Dish** attribution on `854×480` Moroccan streams with **zero HUD turn arrows**.
3. **Redundant Cross-Checks (UK Turn-Arrow Brightness & Cross-Rack Break Order):**
   - Where HUD turn-arrow ROIs exist (`uk_up_*`), compare raw mean ROI brightness (`turn_left` vs. `turn_right` — zero OCR required) against Visit-Parity assignments.
   - Across consecutive racks, verify `breaker[r]` against the match's `break_format` (`alternating` vs. `winner_breaks`, automatically inferred and verified on Moroccan WEQ matches). Any parity disagreement triggers a Layer 4 Exception Card rather than guessing.

---

### Layer 3 — Metric-True `320×640` 2D Geometry Pre-Classifier (Hidden From Blinded Reviewers)

All published tactical-intent labels remain **100% human-adjudicated** (`config/rubric.yaml`), keeping reviewer decisions uncontaminated (pre-labels are **never** rendered in `tools/clip_reviewer.html`). On the isotropic `320×640` coordinate frame (`R ≈ 8.2 px`):

1. **Exact Snooker Raycasting (`t_settle`):** Cast width-$2R$ tangent corridors from `cue_white` to every remaining ball of the incoming player's legal target group (`7+` targets if `OPEN_AFTER_BREAK`, `1` target `eight_black` if group cleared). `0` clear straight corridors flags a geometric **Snooker / Hook** candidate (Category `3`) and tags the following shot as a **Forced Escape** candidate (Category `5`).
2. **True 6-Pocket Mouth Trajectory Check (`[t_strike, t_settle]`):** Measure struck object-ball heading and speed toward the 6 metric pocket coordinates `((0,0), (320,0), (0,320), (320,320), (0,640), (320,640))`. Attacking-speed travel within `1.5` ball diameters (`~25 px`) of a pocket mouth that jaws out flags an **Unforced Pot Miss** candidate (Category `1`).
3. **Soft Containing-Safety Signature:** `Δcue_ball >= 8 px`, low peak kinetic energy, non-pocket object-ball heading, and resting cue/object proximity to cushions or blocking clusters flags an **Intentional Safety** candidate (Category `2`) — audited explicitly in Gate 2.2 to guarantee the Phase 1 soft-safety blind spot is gone.

---

### Layer 4 — 4 Hardened Mathematical Conservation Invariants (Zero-Silent-Pass-Through Shield)

`src/billard_analytics/invariants.py` blocks any match from entering `data/adjudicated/` or benchmark tables unless all 4 invariants hold (or every flagged Exception Card is human-resolved with an audit trail):

1. **Scoreboard & Re-Rack Conservation:**  
   `n_completed_frames == final_score_left + final_score_right`, and `n_total_rack_starts == n_completed_frames + n_illegal_3pt_reracks + n_stalemate_reracks` (where every re-rack must exhibit `Δscore == 0`).
2. **Decoded Track Monotonicity (Occlusion-Aware):**  
   Within every rack, decoded non-potted counts `N_alive(g, k) = N_visible(g, k) + N_occluded(g, k)` satisfy `N_alive(g, k+1) <= N_alive(g, k)` for `g in {group_a, group_b, eight_black}`, with the sole legal exception of `eight_ball_on_break_respotted` on Shot 1. Any ball vanishing outside a pocket trajectory *without* an occluding foreground shadow cone — or reappearing after being decoded `POTTED` — emits an Exception Card.
3. **Visit-Parity, Break-Order & Scoreboard Consistency:**  
   Within every completed frame, Visit-Parity `breaker = player(Visit 1)` must agree with cross-rack `break_format` continuity (e.g., `alternating` breaks) and, when present, UK turn-arrow brightness polarity. All early-8 / 8-ball-scratch / concession frame endings (where `n_black` was still `1` at concession or `n_winner_group > 0`) emit a mandatory 1-click verification card so concessions or fouls never invert Visit-Parity attribution!
4. **Break-Aware & Multi-Strike Shot-Count Sanity:**  
   For any single-visit clearance of group `g`, total counted strikes `sum(n_strikes)` in that visit must satisfy `sum(n_strikes) >= balls_remaining_in_g_at_visit_start + 1 - verified_multi_ball_pot_excess` (accounting for multi-ball break drops and multi-ball combination/plant drops). Flags any camera cutaway or rapid runout where missed strikes would inflate clearance or pace stats.

---

### Layer 5 — Benchmark Validity Guards & Realistic Human Quality Gate (`~5–7 min/match`)

1. **Shot-Pace Censoring Guard (`Shot #2+` Primary, `Shot #1` Guarded):**
   - Primary cross-cohort tempo comparisons use **`Shot #2+ in Runout`** strictly stratified by verified `shot_clock_regime` (`uk_up_30s`, `uk_up_15s_endgame`, `morocco_weq_45s`).
   - `Shot #1 of Visit` walk-in pace is reported **only** when match-level `Shot #1` uncensored coverage is `>= 70%` (preventing UK TV cutaway survivorship bias where `91%` of `Shot #1` walk-ins were cut away in Phase 1).
2. **Mitigating Visual Cohort Recognition & Equipment Confounds:**
   - Because reviewers can visually distinguish `1280×720` UK TV studios from `854×480` Moroccan club streams even with HUD masks, **inter-rater reliability (`Cohen's κ >= 0.85`)** with a second independent blinded reviewer is introduced starting in **Phase 2.4** (on a 50-clip stratified subset) rather than waiting until the end of 50 matches.
   - All Unforced Miss rates are reported both pooled and stratified by **`Routine` vs. `Medium` vs. `Tough`** (`q/w/e` in `config/rubric.yaml`), isolating pure execution errors (`Routine` misses) from table cloth speed and tight pro-cut TV pocket acceptance.
   - In **Phase 2.5**, include a **"Moroccan Players on International / UK TV Tables"** sub-cohort (WEPF World Championships / Ultimate Pool International broadcasts) so Moroccan and UK players are also compared on the **exact same tables, pockets, lighting, and shot clocks**.
3. **Human Effort Budget per Full Match (`100%` `$0`-API, `100%` Audited):**
   - Confirm auto-verified Rack & Dish / Reverse Dish keyframe strips (`~2–6 cards/match`): **~45 sec**.
   - Resolve Layer 4 Conservation / Concession Exception Cards (`~0–3 cards/match`): **~45 sec**.
   - Tag clean non-winning visit-ending clips in `tools/clip_reviewer.html` (`~25–45 clips/match` + 18% duplicates, after eliminating Phase 1's 77.7% mid-runout pot spam): **~4–5.5 min**.
   - **Total:** **`~5–7 min/match`** (~2.5–3.5 hours total human review for 30 full matches).

---

## 4. Decomposed Multi-Phase Implementation Roadmap & Hard Go/No-Go Gates

Implementation is decomposed into **6 sequential sub-phases (`Phase 2.0` → `Phase 2.5`)**. **No sub-phase may begin until every quantitative Pass/Fail Gate of the preceding sub-phase passes**, guaranteeing each step moves directly and measurably toward the `README.md` benchmark goal.

---

### Phase 2.0 — 10-Rack Golden Ground Truth, Metric `320×640` Calibration & Rules Audit
**Scope & Deliverables:**
1. Build a lightweight browser timestamp logger (`tools/golden_rack_logger.html` supporting **zero-download YouTube IFrame API playback** mapped via `source_offset_sec`, plus optional lightweight Colab-trimmed 5-rack preview clips — never downloading multi-GB full-match MP4s locally) and commit human-verified ground truth (`data/golden/ten_rack_golden_truth.csv` + `ten_rack_shots_truth.csv`) across **10 complete racks**:
   - **5 consecutive racks** from `uk_up_masters_2026_final` (`1280×720` multi-cam TV).
   - **5 consecutive racks** from `ma_weq3_final` (`854×480` static stream, zero turn arrows).
   - Logged per rack & shot: exact `break_t_sec`, `breaker`, `winner`, `break_outcome`, `rack_and_dish`, `reverse_dish`, `balls_remaining_at_visit_start`, `had_ball_in_hand`, frame-end type (`legal_8ball` / `foul_8ball` / `concession`), every `t_strike`, `is_pot`, and every visit-ending miss / soft safety / snooker / foul timestamp.
2. Add metric-true `320×640` (`1:2`) canonical homography + 3D sphere-parallax footpoint helper (`src/billard_analytics/calibration.py`) and extend `config/matches.yaml` with `ball_set_palette`, verified `break_format` on Moroccan WEQ, and `uk_up_*` shot-clock ROIs.

**Gate 2.0 (Must Pass Before Phase 2.1):**
- [ ] `10/10` golden racks (`~120–160` shots) schema-validated with working clickable YouTube `?t=...s` links and verified Moroccan break format + UK shot-clock regime rules.
- [ ] Visual overlay check on all 4 matches confirms `320×640` metric warp renders circular cushions in `1:2` proportion, places all 6 pockets within `<= 6 px` (~1.8 cm) of `((0,0), (320,0), (0,320), (320,320), (0,640), (320,640))`, and keeps top-cushion-frozen balls inside the `320×640` boundary after parallax footpoint correction.

---

### Phase 2.1 — Native-Crop 1-Class `{ball}` Detector & Glare-Trimmed Lab Classifier
**Scope & Deliverables:**
1. Extract ~250 settled, padded native table crops across all 4 cached matches (`1280×720` UK + `854×480` Morocco, oversampling tight 2–4 ball clusters, rail-frozen balls, and high-glare canopy zones; strictly holding out the 10 Golden Racks from training if fine-tuning on other match windows, or evaluating via match-stratified split).
2. Benchmark pretrained pool YOLO weights vs. a Colab T4 fine-tuned **1-class `{ball}` YOLOv8s / YOLO11s (`imgsz=960`, `NMS IoU=0.50`)** paired with the **Glare-Trimmed CIE-Lab + Hungarian Cardinality Classifier** (`src/billard_analytics/ball_detector.py`).

**Gate 2.1 (Must Pass Before Phase 2.2):**
- [ ] Unoccluded ball detection recall **`>= 98.5%`** and precision **`>= 99.0%`** on **both** UK (`1280×720`) and Morocco (`854×480`) held-out frames (`<= 1.5 pp` UK vs. Morocco recall gap), including **`>= 96%`** recall on touching 2–3 ball clusters.
- [ ] Per-ball 4-class color accuracy (`{cue_white, group_a, group_b, eight_black}`) **`>= 98.5%`** on unoccluded balls (zero yellow-glare -> `cue_white` collapse on Moroccan `854×480` frames).
- [ ] T4 GPU inference runtime **`<= 15 ms/keyframe`** (`<= 6s` per 1-hour match).

---

### Phase 2.2 — Fast Keyframe Extractor, 16-Ball Viterbi Occlusion Tracker & International Rules Engine
**Scope & Deliverables:**
1. Implement `src/billard_analytics/ball_state.py`:
   - `3–4 fps` FFmpeg/NVDEC coarse calm-window scanner (`>= 0.45s` unoccluded-felt stillness) + `25 fps` transition window refiner + `2–8 kHz` audio/motion `n_strikes` counter.
   - Rack-level **16-Ball Viterbi Belief Tracker** (`VISIBLE`, `OCCLUDED_BY_BALL` via oblique camera-ray shadow cones, `OCCLUDED_BY_PLAYER`, `POTTED`).
   - Full **International 8-Ball Transition Engine** (`OPEN_AFTER_BREAK`, 8-ball break respot, legal two-color skill shots, scratch + post-settle cue-teleport `had_ball_in_hand`, `illegal_3pt_rerack` & `stalemate_rerack`, and routing all non-winning visit endings to review).

**Gate 2.2 — Evaluated on the 10-Rack Golden Test Bench (Must Pass Before Phase 2.3):**
- [ ] **Overall Shot Recall `>= 97%`** on both UK (5 racks) and Morocco (5 racks), with **`<= 3 pp` UK vs. Morocco parity gap** and `<= 2%` false shot triggers.
- [ ] **Soft Containing-Safety Recall `>= 95%`** on golden-truth soft safeties (proving Phase 1's `0/17` Moroccan safety artifact is eliminated).
- [ ] **False-Pot Clip Leak Rate `<= 5%`** among shots routed to `tools/clip_reviewer.html` (down from **`77.7%`** in Phase 1), while capturing **`>= 98%`** of true non-winning visit endings (including foul pots/scratches).
- [ ] **Ball-in-Hand (`had_ball_in_hand`) F1 `>= 95%`** and **Rack Boundary Recall/Precision `100%`** (`10/10` racks).
- [ ] End-to-end Colab wall-clock runtime (scan + T4 YOLO + Viterbi) **`<= 2.5 minutes` per 1-hour match**.

---

### Phase 2.3 — Plateau Scoreboard Reader, Visit-Parity Attribution, Metric Geometry & Conservation Shield
**Scope & Deliverables:**
1. Implement `src/billard_analytics/player_anchor.py` (10-class plateau digit matcher + monotonic `+1` Viterbi scorebug/shot-clock reader + deterministic **Visit-Parity Back-Propagation** + UK turn-arrow brightness & cross-rack break-order cross-checks).
2. Implement `src/billard_analytics/geometry_tactics.py` (`320×640` metric snooker raycaster, true 6-pocket mouth trajectory check, soft-safety kinematic descriptors — strictly isolated from public `review_queue.csv`).
3. Implement `src/billard_analytics/invariants.py` (all 4 conservation invariants + HTML/Markdown timestamped Exception Card generator + hard report-entry blocker).

**Gate 2.3 — Evaluated on the 10-Rack Golden Test Bench (Must Pass Before Phase 2.4):**
- [ ] **Plateau Scoreboard Accuracy `100%`** across all frame transitions on both UK and Moroccan golden slices, plus verified UK shot-clock regime tagging.
- [ ] **Breaker, Frame Winner, Rack & Dish, and Reverse Dish F1 = `100%`** (`10/10` golden racks, including exact `balls_remaining_at_visit_start` on `854×480` Morocco with zero turn arrows).
- [ ] **Conservation Shield Adversarial Unit Tests `100%` Pass:** Synthetic injection of a missed break, misread score, occluded ball drop, concession frame, and merged cutaway shot each deterministically trigger their exact Exception Card and block report export (`0` silent pass-throughs; `0` unresolved errors on clean golden racks).

---

### Phase 2.4 — Full 4-Match Pilot Re-Run, Expanded Pro Metrics & Inter-Rater `κ` Validation
**Scope & Deliverables:**
1. Extend `src/billard_analytics/stats.py` and `notebooks/04_benchmark_report.ipynb` with the 4 expanded pro metrics (**Break Control Profile**, **Open-Table Clearance % by Balls Remaining & BIH Conversion %**, **Safety Effectiveness %**, **8-Ball Clutch Conversion %**) and the **`Shot #2+` vs. `>=70%`-coverage `Shot #1` Pace Censoring Guard**.
2. Run the full Phase 2 engine across all 4 cached pilot matches (`uk_up_masters_2026_final`, `uk_up_series_gf_wr1`, `ma_weq3_final`, `ma_weq4_masters_final`), resolve all Layer 4 Exception Cards (`0` unresolved), and adjudicate clean visit-ending clips in `tools/clip_reviewer.html`.
3. Conduct a **50-clip stratified inter-rater check** with a second independent pool-knowledgeable reviewer using `tools/clip_reviewer.html`.

**Gate 2.4 — Audited 4-Match Baseline Gate (Must Pass Before Scaling to 20–50 Matches):**
- [ ] **`0` unresolved Layer 4 conservation errors** across all 4 full matches (`100%` of frames reconcile exactly to final broadcast scores).
- [ ] Measured human verification + clip review time **`<= 8 minutes` per match**, with key-`0` (`not_turn_ending_pot`) waste **`<= 8%`** across all 4 matches.
- [ ] Intra-rater **`Cohen's κ >= 0.90`** on injected duplicates AND inter-rater **`Cohen's κ >= 0.85`** on the 50-clip dual-reviewer subset.
- [ ] Complete, audited 4-match evidence ledger published (`data/adjudicated/`) where 100% of reported Rack & Dishes, Reverse Dishes, and Unforced Misses (`Routine / Medium / Tough`) resolve to verified YouTube `?t=...s` timestamps.

---

### Phase 2.5 — Scale to 20–50+ International Matches (With Same-Arena Control Sub-Cohort)
**Scope & Deliverables:**
1. Expand `config/matches.yaml` to **15–25+ late-stage International 8-Ball matches per cohort**, explicitly adding a **"Moroccan Players on International / UK TV Tables"** sub-cohort (WEPF Worlds / Ultimate Pool International broadcasts) alongside domestic Moroccan WEQ finals and Europe/UK Ultimate Pool stages to control directly for pocket tightness, cloth speed, camera resolution, and shot-clock pressure.
2. Process batches incrementally through the automated Phase 2 Colab pipeline + Layer 4 Conservation Shield + `~5–7 min/match` human adjudication pass.

**Gate 2.5 — Final Community-Proof Benchmark Release Gate:**
- [ ] Cluster-adjusted statistical power achieved (**`>= 15` matches / `>= 200` completed racks per cohort**) with cluster-bootstrap 95% CIs (`match_id` / `rack_id` clusters) narrow enough to detect meaningful (`>= 8–10 pp`) cohort differences.
- [ ] Every match in the final release has **`0` unresolved conservation errors**, stratified equipment/clock context, dual-reviewer `κ >= 0.85` audit coverage, and a 100% clickable public YouTube `?t=...s` evidence ledger.

---

## 5. Summary of Locked Engineering Decisions

| Design Area | Locked Phase 2 Decision |
| :--- | :--- |
| **Canonical Table Geometry** | **Detect on padded unwarped native crop** (`imgsz=960`), shift centroids to cloth contact footpoints ($z=R$ parallax fix), then project to **metric-true `320×640` (`1:2`, ~3.1 mm/px)** coordinates with exact 6 pockets at `((0,0), (320,0), (0,320), (320,320), (0,640), (320,640))`. |
| **Ball Detector & Color** | Fine-tuned **1-class `{ball}` YOLOv8s/11s** (`NMS IoU = 0.50`) + **top-25%-luminance glare-trimmed CIE-Lab** classifier + Hungarian cardinality constraints (`ball_set_palette` configurable per match). |
| **Oblique Ball Occlusion** | **Rack-level 16-Ball Viterbi Belief Tracker** (`VISIBLE`, `OCCLUDED_BY_BALL` via sightline shadow cones, `OCCLUDED_BY_PLAYER`, `POTTED`); raw single-frame drops never emit unverified pots. |
| **Fast Runouts & Cutaways** | Coarse `3–4 fps` FFmpeg/NVDEC scan emits keyframes on **`>= 0.45s` unoccluded-felt calm** (tolerating player rail-leans) + `2–8 kHz` audio/motion `n_strikes` counter across occlusions/cutaways. |
| **Player & Visit Attribution** | **Plateau 10-class digit matcher** + **Visit-Parity Back-Propagation** (`player(v)` derived deterministically from strict International 8-Ball 1-visit alternation + frame winner), cross-checked against UK turn-arrow brightness and cross-rack break format. |
| **Shot-Pace & Confound Guards** | Cross-cohort pace claims restricted to **`Shot #2+` mid-runout rhythm** within matched clock regimes (`Shot #1` requires `>=70%` uncensored coverage); misses stratified by `Routine / Medium / Tough`; early 50-clip inter-rater `κ >= 0.85` check + Same-Arena International sub-cohort. |
| **Compute Split (Zero Local Overload)** | **All heavy/medium compute on Google Colab (T4 GPU + Colab CPU)** via VS Code Colab kernels (FFmpeg, frame crops, YOLO training/inference, full-match scans, clip exports). Local machine runs **only** sub-second synthetic `pytest` math/schema tests and zero-install browser HTML UIs (`clip_reviewer.html`, `golden_rack_logger.html`). |
| **Zero-API Exception Policy** | **100% `$0`-API** execution on Colab T4 GPU + CPU; all Layer 4 conservation/concession exception cards are 100% human-resolved with full timestamp auditability. |
