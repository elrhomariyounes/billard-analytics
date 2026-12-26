# Morocco vs. Europe/UK 8-Ball Pool Benchmark — Direction & Technical Specification

> **Status:** Direction locked (pre-implementation).  
> **Phase 1 Goal:** Build a transparent, auditable, **$0-API-cost** video analytics workflow that converts 4 pilot International 8-Ball Pool matches into fair, timestamp-verifiable statistics.

---

## 1. Locked Direction & Guiding Principles

We are proceeding with **Concept A: Signal-First Kinematics + Human Clip Adjudication**:

1. **Deterministic signal processing for timing & slicing:** Use lightweight computer vision and audio transient analysis to gate camera cuts, measure exact ball-rest-to-cue-strike shot pace, propose rack/visit boundaries, and auto-export short review clips.
2. **Human domain expertise for tactical intent:** Never rely on a black-box classifier to separate an unforced miss from an intentional safety, snooker, or two-way shot. A trusted pool-knowledgeable reviewer adjudicates muted, HUD-masked 8–12s turn-ending clips against a pre-registered rubric.
3. **Heavy compute off the local machine:** All video slicing, frame processing, and clip generation run on **Google Colab** (via the VS Code Google Colab extension), with checkpoints and media persisted in **Google Drive**.
4. **Zero paid AI APIs in Phase 1:** No Gemini API, Vertex AI, or `gemini-decision-2` calls during this phase.
5. **Auditability first:** Every reported Rack & Dish, Reverse Dish, and Unforced Miss links directly to its exact public YouTube timestamp (`?t=...s`) alongside match metadata and uncertainty bounds.

---

## 2. Pilot Match Scope & Ruleset Assumptions

### Locked Pilot Matches (~5–6 Hours Total Match Footage)

| `match_id` | Cohort | Event & Stage | Players | YouTube ID | Match Window |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `uk_up_masters_2026_final` | Europe/UK | Ultimate Pool Masters 2026 — **Final** | Callum Singleton vs. Declan Brennan | `vMYuTdOv0T4` | Full video (trim intro/outro after probe) |
| `uk_up_series_gf_wr1` | Europe/UK | UP Series Grand Final — **Winner Round 1** *(kept for pilot: #1 vs. #3 ranked players)* | Tom Cousins vs. Rob Dagnall | `sMNNHc_DKoY` | Full video (trim intro/outro after probe) |
| `ma_weq3_final` | Morocco | World Eightball Qualifier 3 — **Final** | Abderrahim Bendouro vs. Soulaiman Ouzzaouit | `FhgQ-HzvYRE` | `10:49:53` → `11:53:12` (~63m 19s) |
| `ma_weq4_masters_final` | Morocco | World Eightball Qualifier 4 Masters — **Final** | Abderrahman Ech-chorfy vs. Khalil RJ | `k2atv5vC0Rc` | `04:42:12` → `06:18:41` (~96m 29s) |

### Ruleset & Confound Controls (International 8-Ball Rules)
* **Shared Ruleset:** Standard **International 8-Ball Rules** (ball-in-hand anywhere on fouls; combination shots legal).
* **No Golden Break:** Under standard International Rules played in both circuits, legally potting the 8-ball on the break does **not** win the frame—the 8-ball is **re-spotted** and the breaker continues if the break is legal and foul-free.
* **3-Point Legal Break Rule:** A legal break requires ≥3 points (1 point per ball potted + 1 point per ball crossing the center line; max 1 point per ball). Failing this triggers an **illegal break re-rack**, tracked separately (`illegal_3pt_rerack`) so it is never counted as a completed frame or dry break.
* **Break Format:** Alternating breaks in Ultimate Pool; Moroccan WEQ break format logged as `unconfirmed` until verified directly from the footage.
* **Shot Clock Regime (Hard Comparison Guard):**
  * UK Ultimate Pool broadcasts enforce a shot clock (exact regime, e.g. 30s dropping to 15s, verified from footage).
  * Moroccan WEQ shot-clock status is explicitly recorded as `unconfirmed` until verified from footage.
  * **Reporting rule:** Raw shot-pace seconds are **never** compared head-to-head across mismatched shot-clock regimes without explicit clock-regime labels and stratification.

---

## 3. What We Will Use (Tools, Stack & Infrastructure)

### Compute, Storage & Version Control
| Component | What We Will Use | Role & Guardrails |
| :--- | :--- | :--- |
| **IDE & Notebook Host** | **VS Code + Google Colab Extension** | Author `src/`, `config/`, and notebooks locally; execute notebooks remotely on Colab kernels. |
| **Cloud Compute** | **Google Colab (CPU / High-RAM CPU)** | Default runtime for Phase 1. OpenCV kinematics, `ffmpeg`, and audio onset analysis are CPU-bound—avoiding unnecessary GPU Compute Unit burn. |
| **Persistent Media Cache** | **Google Drive** (`/MyDrive/billard-analytics-cache/`) | Stores 720p CFR trimmed slices, 10-minute kinematic checkpoints, diagnostic plots, and muted review bundles (4+ TB available; survives Colab idle/session resets). |
| **Version Control** | **Git + Public GitHub Repo** (`elrhomariyounes/billard-analytics`, branch `main`) | Colab runs `git clone`/`git pull` + `pip install -e .` on startup and logs the exact commit SHA into every output manifest. `.gitignore` blocks all video/audio/private files from Git; `.gitattributes` enforces `LF` line endings across Windows ↔ Colab Linux. |

### Python & Media Tooling (Installed on Colab Runtime)
* **Media Ingest & Slicing:**
  * `yt-dlp` — metadata inspection (`--skip-download`) and padded section downloads (`--download-sections "*START-END"`, capped at **720p 25/30fps** segmented streams to avoid pulling full 11h/5h VODs).
  * `ffmpeg` / `ffprobe` — fast stream-copy padding (`±15s`) followed by clean CFR (constant frame rate) normalization, exact `source_offset_sec` tracking, audio track extraction, and muted + HUD-masked 8–12s clip export.
  * *Fallback contingency:* If Colab datacenter IPs hit YouTube rate limits during Milestone 1, pull the 4 padded slices once via lightweight `-c copy` locally (zero re-encoding) and upload them to Google Drive.
* **Signal-First Kinematics & Audio Analysis:**
  * `opencv-python-headless` + `numpy` — 4-corner perspective homography (`640×320` canonical table view), cloth-hue ratio, rail-border SSIM camera-cut gate, border-connected occlusion filtering, and compact interior ball-motion energy.
  * `scipy` / `librosa` — 2–8 kHz impulsive spectral flux onset snapping, gated by rolling ambient noise floor SNR.
* **Data, Config & Statistics:**
  * `pyyaml` — match metadata, ROI coordinates, HUD blinding boxes, and locked rubric config.
  * `pandas` + `pyarrow` — lightweight CSV/Parquet telemetry and checkpoint tables.
  * `scipy` + `matplotlib` — Wilson score intervals, rack/match cluster-bootstrap confidence intervals, medians/IQRs, Cohen's κ (intra-rater consistency), and diagnostic timelines.
* **Human Clip Adjudication UI:**
  * `tools/clip_reviewer.html` — a single self-contained offline HTML5 + JavaScript keyboard-driven reviewer (zero server, zero install, `localStorage` autosave, CSV export).

### Explicitly Excluded in Phase 1
* Paid AI APIs (no Gemini API, Vertex AI, or `gemini-decision-2`).
* Local GPU workloads (GTX 950M 2 GB stays unused).
* Heavy media (`*.mp4`, `*.mkv`, `*.wav`) or private unblinding keys committed to Git.

---

## 4. Planned Repository & Drive Layout

```text
billard-analytics/                     # Public Git repo (code, configs, lightweight CSVs only)
├── README.MD
├── .gitignore
├── .gitattributes
├── pyproject.toml
├── docs/
│   └── DIRECTION.md                   # This document
├── config/
│   ├── matches.yaml                   # URLs, windows, rules/clock metadata, table ROIs, HUD masks
│   └── rubric.yaml                    # Locked 5-category shot taxonomy & edge-case definitions
├── src/billard_analytics/
│   ├── ingest.py                      # Padded section download, CFR normalization, YouTube offset map
│   ├── kinematics.py                  # Main-cam gate, occlusion filter, ball motion, SNR audio snap
│   ├── segmentation.py                # Rack/break/HUD proposals & Match Skeleton verification helpers
│   ├── clips.py                       # Muted + HUD-masked clip export & shuffled blind queues
│   └── stats.py                       # Cohort tables, cluster-bootstrap CIs, intra-rater kappa
├── notebooks/
│   ├── 00_colab_setup_check.ipynb     # Drive mount, git pull, Colab IP yt-dlp probe
│   ├── 01_ingest_and_roi.ipynb        # Slice caching to Drive + 1-frame ROI/HUD coordinate capture
│   ├── 02_kinematics_extract.ipynb    # Checkpointed 10-min chunk kinematics per match
│   ├── 03_export_review_clips.ipynb   # Blinded clip bundle & intra-rater duplicate injection
│   └── 04_benchmark_report.ipynb      # Final stats, CIs, and clickable YouTube evidence ledger
├── tools/
│   └── clip_reviewer.html             # Offline browser hotkey tagging tool
└── data/
    ├── metadata/                      # Verified match ruleset/clock tables
    ├── telemetry/                     # Compact per-shot & per-rack CSVs (KB-sized)
    ├── labels/                        # Exported reviewer CSVs
    └── adjudicated/                   # Public timestamped evidence ledger
```

```text
Google Drive: /MyDrive/billard-analytics-cache/   # Private cache (never in Git)
├── slices/                            # Cached 720p CFR match slices
├── checkpoints/{match_id}/            # Idempotent 10-min kinematic chunks
├── diagnostics/{match_id}/            # Overlay debug frames & motion plots
└── review_bundles/{bundle_id}/        # Muted clips, private unblinding key, reviewer HTML
```

---

## 5. Broadcast-Resilient Signal Strategy (No VLMs)

To handle UK multi-camera TV broadcasts and Moroccan static livestreams fairly without differential error:

1. **1-Reference-Frame Table Gate (`is_main_cam`):**
   * Mark 4 inner cushion corners on one clean wide frame per match and warp the table to a canonical `640×320` top-down view.
   * Track **cloth-hue coverage** (calibrated per match for blue/green cloth and lighting), **rail-border SSIM** (static cushions/pockets), and **whole-frame cut deltas** (replays/stinger wipes).
   * State machine: `MAIN_CAM_CLEAR` (active tracking) · `NON_MAIN_CAM / REPLAY` (pauses timers; flags affected shots `timing_censored = true`) · `OCCLUDED` (referee/player blocking static camera; pauses triggers).
2. **Separating Moving Balls from Leaning Players / Practice Strokes:**
   * Erode the canonical playing surface mask inward (~5%) to ignore rail-edge body movement.
   * Filter frame-difference connected components: keep compact interior ball-sized blobs (`~0.04%–1.0%` of table area) and discard large border-connected blobs (player torso/arm/cue leaning over rails).
3. **Visual-First, SNR-Gated Audio Snapping:**
   * Visual interior-ball motion onset is always the primary detector (prevents neighboring-table clacks or crowd noise from creating false shots on Moroccan club streams).
   * Compute a rolling ambient high-frequency noise floor per match during still frames. Only when local 2–8 kHz impulsive SNR exceeds threshold (e.g., `> 6 dB`), snap `t_strike` within `[-0.35s, +0.15s]` of visual onset; log `timing_source` (`visual_audio_snap` vs. `visual_only`) on every shot.
4. **Automated Proposals + Quick Match Skeleton Verification:**
   * Kinematics automatically proposes **break bursts** (long re-rack stillness + wide kinetic explosion) and, where a HUD exists, tiny fixed-ROI pixel transitions propose **visit switches** and **score changes**.
   * A fast human skeleton pass (~10 min/match jumping between ~12–15 racks and ~30–40 visit transitions) confirms rack outcomes, breaker, winner, break outcome (`wet_legal` / `dry_legal` / `scratch_or_foul` / `illegal_3pt_rerack`), Reverse Dish tags, and visit-ending non-pot shot IDs—guaranteeing 100% accurate Rack & Dish and Reverse Dish counts without fragile pocket-drop CV.

---

## 6. Metrics, Rubric & Statistical Reporting

### Core & Supporting Metrics
* **Rack & Dish (Break & Dish):** Reported per **total legal breaks** AND per **wet legal breaks** (no Golden Break under International Rules).
* **Reverse Dish:** Clearing the table on first visit after opponent's dry break, miss, or foul—explicitly tagged with **`balls_remaining_at_visit_start`** and **`had_ball_in_hand`** (`true`/`false`) to preserve full difficulty context.
* **Unforced Misses:** Reported per rack, per visit, and **per 100 estimated pot attempts** (using visit shot counts minus safeties/fouls).
* **Shot Pace:** `t_strike - t_rest` (balls at complete rest to cue-tip contact), split into **Shot #1 of Visit** (tactical assessment/walk-in) vs. **Shot #2+ in Runout** (potting rhythm), excluding breaks, extensions, camera-cut censored shots, and referee interruptions; reported as **median + IQR + P90** and strictly labeled by shot-clock regime.
* **Supporting Context Metrics:** Legal/dry/illegal-3pt break rates, Open-Table 1-Visit Clearance rate, Ball-in-Hand conversion rate, Safety success / forced-error rate, and Foul rate.

### Locked 5-Category Shot-Intent Rubric (`config/rubric.yaml`)
Every confirmed turn-ending non-pot shot is exported as a **muted (`-an`), HUD-masked 8–12s clip** (`[t_strike - 4s, min(t_settle + 2s, t_strike + 8s)]`), shuffled across all 4 matches with opaque IDs (`clip_0001.mp4`), and tagged in `clip_reviewer.html`:

| Key | Category | Operational Criteria |
| :--- | :--- | :--- |
| `1` (+ `q`/`w`/`e`) | **Unforced Pot Miss** (`Routine` / `Medium` / `Tough`) | Clear attacking line to a pocket, attacking pace, no obvious tactical cover; ball misses or jaws out. |
| `2` | **Intentional Safety / Containing** | Defensive speed/angle (rolling up, tapping safe to cushion, tying up balls, parking cue ball long) with no realistic pot. |
| `3` | **Intentional Snooker / Hook** | Deliberate attempt to hide the cue ball behind blocking balls to deny a direct line. |
| `4` | **Two-Way Shot** | Controlled pocket-speed pot attempt designed so a miss leaves the cue or object ball safe. |
| `5` | **Forced / Escape / Unclassifiable** | Snooker escapes, forced kicks/banks, deliberate cluster breakups with no pot on, or camera-obscured strokes. |

### Credibility & Statistical Rigor (Streamlined for Solo Expert Reviewer)
* **Blinded Intra-Rater Self-Consistency Check:** Automatically inject **15–20% duplicate clips** under distinct opaque IDs spaced apart in the shuffled queue to report **intra-rater Cohen's κ** with zero extra reviewers required.
* **Pre-Registered Rubric:** `config/rubric.yaml` is committed to Git before clip tagging begins.
* **Small-Sample Honesty:** Report **per-player breakdowns** alongside regional aggregates, using **Wilson score intervals** for proportions and **cluster-bootstrap CIs** (resampled at the rack/match level, not IID shots), with explicit sample-size caveats for the 4-match pilot.
* **Clickable Public Evidence Ledger:** Publish a lightweight table linking every counted Rack & Dish, Reverse Dish, and Unforced Miss directly to its exact YouTube `?t=...s` URL so any viewer can inspect any call directly.

---

## 7. Exact First Milestone (30-Minute End-to-End Validation Test)

Before processing all 4 full matches, run **Milestone 1** on two 15-minute slices:
* **UK Slice:** `vMYuTdOv0T4` (*Masters 2026 Final*), `00:05:00–00:20:00`
* **Moroccan Slice:** `FhgQ-HzvYRE` (*WEQ 3 Final*), `10:49:53–11:04:53`

### Milestone 1 Pass/Fail Gates
1. **VOD & Sync:** Clean 720p CFR slices cached on Drive (verifying whether Colab IP works directly with `yt-dlp` or triggers the local `-c copy` fallback); 0 frozen intro frames; `< 0.25s` A/V drift; accurate YouTube `?t=` back-mapping; Moroccan WEQ break & shot-clock rules verified visually.
2. **ROI & Blinding Masks:** Warped `640×320` top-down views align cleanly with cushions on both slices; HUD names/logos masked cleanly.
3. **Camera-Cut & Occlusion Gate:** `≥ 95%` accuracy separating `MAIN_CAM` vs. cut/replay on the UK slice; `≤ 5%` false shot triggers from leaning players/practice strokes on both slices.
4. **2-Rack Timing Audit:** Against manual ground truth on 2 racks per slice (~25–35 shots), `≥ 90%` shot recall on *both* slices (`≤ 5 pp` recall gap between UK and Morocco) and median absolute error `≤ 0.5s` on `t_strike` and shot-pace intervals.
5. **Clip Reviewer Round-Trip:** Export 10–15 muted, HUD-masked clips across both slices → tag via `tools/clip_reviewer.html` → verify exported CSV joins cleanly back to clickable YouTube `?t=` URLs.
