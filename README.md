# IE-7615 Generative Project: From Words to Worlds

Text-to-image generation using Transformer text encoders (CLIP / OpenCLIP) and pre-trained latent
diffusion models. Two checkpoints are compared on the same captions and settings: **Stable Diffusion v1.5**
and **Stable Diffusion v2.1-base**.

Course: IE 7615 Deep Learning for AI.

## Status
- Milestone 1 (setup, dataset preparation, text→embedding baseline, sample testing): complete.
- Milestone 2 (baseline conditional generation, guidance and noise-schedule tuning): complete.
- Milestone 3 (full evaluation: 8 generation runs on the 1,000-image FID set, FID/KID/IS/CLIP metrics,
  blind human ratings, per-category breakdown): complete, report submitted 12/4/26.
- Final deliverables (live demo app, IEEE final report, presentation slides): demo app complete;
  report and slides due 12/13/26.

No model is trained or fine-tuned: both checkpoints are used as released, and the project studies how
captions and sampling settings (guidance, scheduler, steps) change the output.

## Repository structure

```
.
├── README.md
├── requirements.txt                 # pinned library versions
├── data/
│   ├── manifest.csv                 # 2,000 image–caption pairs (image_id, file_path, caption)
│   ├── preprocessing_config.json    # rules used to build the manifest
│   ├── prompt_set_m2.csv            # the 10 Milestone 2 test prompts
│   ├── fid_reference_ids.json       # 1,000-image FID reference set (Milestone 3)
│   ├── manifest_longest.csv         # manifest + caption_longest (Milestone 3)
│   ├── caption_tags_m3.csv          # caption-type tags for the 1,000 FID captions
│   ├── caption_tag_rules.json       # the keyword rules behind the tags
│   ├── rating_sample_m3.csv         # the 50 blind-rating captions
│   └── rating_key_m3.csv            # which model is A / B for each rating pair
├── notebooks/
│   ├── 01_data_prep.ipynb
│   ├── 02_text_embeddings_sd15.ipynb
│   ├── 02_text_embeddings_sd21.ipynb
│   ├── 03_eval_sets.ipynb
│   ├── 03b_m3_inputs.ipynb
│   ├── 03c_text_embeddings_longest_sd15.ipynb
│   ├── 03c_text_embeddings_longest_sd21.ipynb
│   ├── 04_generate.ipynb
│   ├── 05_evaluate.ipynb
│   ├── 06_generate_m3.ipynb
│   ├── 06b_rating_sheet.ipynb
│   ├── 07_metrics.ipynb
│   ├── 08_category_breakdown.ipynb
│   ├── 09_gallery_image.ipynb
│   └── 10_demo_app.ipynb
├── results/
│   ├── milestone1/                  # per-model configs, token stats, figures
│   ├── milestone2/                  # generation logs, CLIP scores, plots, samples, report
│   ├── milestone3/                  # run logs, configs, completeness checks, metrics, plots, report
│   │   ├── category/                # CLIP score by caption type
│   │   └── rating/                  # rating booklet, template, one ratings_<name>.csv per rater
│   └── demo/                        # demo app screenshot
└── src/
    └── track_runs.py                # checks all 8 Milestone 3 runs against the plan
```

Images and embeddings are not stored in this repo (see [Data and large files](#data-and-large-files)).

## Setup

Developed and tested on Google Colab with a T4 GPU.

### 1. Google Drive working folder
All notebooks read and write a shared Drive folder at <https://drive.google.com/drive/folders/10ZaS0nFiGMs0Bc-1G9cuR4TB_wbmR2VU?usp=sharing>:

```
MyDrive/IE7615_Project2/
├── requirements.txt
├── notebooks/            # Colab copies of the notebooks in this repo
├── data/
│   ├── the CSV and JSON files listed above
│   ├── raw/              # captions_val2017.json
│   └── processed_512/    # 2,000 processed images (Drive only)
├── embeddings/           # text_embeddings_*.pt, first and longest captions (Drive only)
└── results/
    ├── milestone1/       # configs, token stats, figures, individual samples
    ├── milestone2/       # logs, scores, plots, samples, report
    │   └── images/       # 420 generated images and review sheets (Drive only)
    ├── milestone3/       # run logs, configs, completeness checks, metrics, plots
    │   ├── images/       # 8 runs × 1,000 generated images, one folder per run tag (Drive only)
    │   ├── category/     # CLIP score by caption type
    │   └── rating/       # rating booklet, template and one ratings_<name>.csv per rater
    └── demo/             # demo_log.csv and images/ from live prompts (Drive only)
```

The folder is shared with team members by name with Editor access. A shared folder appears under
**Shared with me**, not **My Drive**, so the path above will not resolve until you add a shortcut.
Right-click the folder → **Organize → Add shortcut** → **My Drive**.

The path is set by `ROOT` in each notebook's first code cell. Run notebooks from your own copy
(File → Save a copy in Drive) so config changes don't overwrite each other.

### 2. Libraries
Each notebook installs the pinned versions from `requirements.txt` before importing anything:

```
torch==2.11.0
torchvision==0.26.0
diffusers==0.42.1
transformers==5.22.0
accelerate==1.15.0
torch-fidelity==0.3.0
gradio==6.33.0
```

If pip reports that it installed or changed a package, restart the session and run all again.
Generation notebooks stop with an error if no GPU is attached.

## How to run

Run the notebooks in order, each with **Runtime → Restart session**, then **Run all**.

### Milestone 1

#### `01_data_prep.ipynb`
Selects one cleaned caption per COCO val2017 image (lowest annotation ID), keeps a seeded 2,000-pair
subset (seed 42, 6 duplicate captions dropped), downloads each image, resizes the shorter side to
512 (LANCZOS) and center-crops to 512×512 RGB PNG.

- **Writes:** `data/manifest.csv`, `data/preprocessing_config.json`, `data/processed_512/`,
  `results/milestone1/example_pairs.png`
- **Rerunning:** existing images are skipped. If a manifest already exists, the new run is compared
  against it and the notebook stops if they differ. Expected output: `Existing manifest identical to this run: True`.
- Uses `data/raw/captions_val2017.json` if present; otherwise downloads the COCO annotations.

#### `02_text_embeddings_sd15.ipynb` / `02_text_embeddings_sd21.ipynb`
Loads the tokenizer and text encoder from each pinned Stable Diffusion checkpoint, embeds all 2,000
captions, verifies the saved embeddings end to end, and generates 5 sample images.

The two notebooks are identical except for three config lines:

| | SD 1.5 | SD 2.1-base |
|---|---|---|
| `CKPT` | `stable-diffusion-v1-5/stable-diffusion-v1-5` | `sd2-community/stable-diffusion-2-1-base` |
| `REVISION` | `451f4fe16113bff5a5d2269ed5ad43b0592e9a14` | `4e63672c03103b6c636b8fb4119ba982469b2955` |
| `MODEL_TAG` | `sd15` | `sd21` |
| Text encoder | OpenAI CLIP ViT-L/14, 12 layers, 768-d | OpenCLIP ViT-H, 23 layers (penultimate), 1024-d |
| Padding token | end-of-text (ID 49407) | `!` (ID 0) |

Both checkpoints are community-maintained mirrors: the original RunwayML SD 1.5 and Stability AI
SD 2.x repositories have been removed from Hugging Face. Revisions are pinned to exact commits so the
weights cannot change underneath the project.

Other shared settings: `SEED = 42`, `STEPS = 30`, `GUIDANCE = 7.5`, `CAPTION_COL = "caption"`, 512×512 output.

- **Writes:** `embeddings/text_embeddings_{MODEL_TAG}_caption.pt`,
  `results/milestone1/embedding_config_{MODEL_TAG}_caption.json`,
  `results/milestone1/token_stats_{MODEL_TAG}_caption.csv`, sample images and figures in `results/milestone1/`
- **Rerunning:** with `OVERWRITE = False` (the default), an existing embedding file is not replaced;
  instead it is checked against the fresh run. Expected output: `matches this run: True`.
  Set `OVERWRITE = True` only to regenerate deliberately, then set it back.
- **Pipeline note:** the SD 1.5 pipeline includes a safety checker; SD 2.1-base does not.

### Milestone 2

#### `03_eval_sets.ipynb`
Fixes the 10 test prompts (the five Milestone 1 difficulty types plus colour binding, visible text,
crowd, food close-up and cluttered indoor) and a 1,000-image FID reference set for Milestone 3.

- **Writes:** `data/prompt_set_m2.csv`, `data/fid_reference_ids.json`, `results/milestone2/prompt_set_m2.png`
- **Rerunning:** both files refuse to change once saved; a rerun checks them instead.

#### `04_generate.ipynb`
Passes the saved Milestone 1 embeddings to the U-Net as `prompt_embeds` and generates every setting
for the 10 prompts at seed 42, 512×512, fp16. Run it once with `MODEL_TAG = "sd15"` and once with
`MODEL_TAG = "sd21"`; nothing else changes between the two runs.

| Sweep | Settings |
|---|---|
| Baseline | DDIM, 30 steps, guidance 7.5 |
| Guidance | 1, 3, 5, 7.5, 10, 15 at DDIM, 30 steps (1 = guidance off) |
| Scheduler | PNDM, DDIM, Euler, DPM-Solver++ 2M × 10, 20, 30, 50 steps at guidance 7.5 |

That is 21 settings × 10 prompts = 210 images per model. Changing the scheduler swaps the sampler
and its timestep spacing; the checkpoint's trained noise schedule is unchanged. The safety checker is
off so timings are comparable and no image is blacked out.

- **Writes:** `results/milestone2/images/m2_{MODEL_TAG}_v1/` (Drive only),
  `results/milestone2/run_log_m2_{MODEL_TAG}_v1.csv`, `results/milestone2/config_m2_{MODEL_TAG}_v1.json`,
  `results/milestone2/run_log.csv` (both models merged), `baseline_grid_m2_{MODEL_TAG}_v1.png`
- **Rerunning:** existing images are skipped, so an interrupted run resumes where it stopped.
  To regenerate a model, move its `images/m2_{MODEL_TAG}_v1/` folder and log out of the way first.

#### `05_evaluate.ipynb`
Scores every image with CLIP (`openai/clip-vit-base-patch32` @ `3d74acf9a2`, score = 100 × cosine of
image and caption), merges the logs, summarises each setting, draws the plots and builds the
submission strips. It does not generate images.

- **Writes:** `clip_scores_m2_{MODEL_TAG}_v1.csv`, `clip_scorer.json`, `summary_by_setting.csv`,
  `plot_clip_vs_guidance.png`, `plot_quality_time_vs_steps.png`, `submission/`, and the step
  review sheets in `images/review/` (Drive only), all under `results/milestone2/`
- **Rerunning:** images that already have a score are skipped (`RESCORE = False`). The strip
  prompts and models are set in the config cell; section 8 clears `submission/` before rebuilding it.

### Milestone 3

Eight runs of 1,000 images each (4 per model) on the 1,000-image FID reference set, with the same
caption IDs for both models. Fixed for every run: DDIM, 30 steps, 512×512, fp16, safety checker off,
per-image seeds (42 + `image_id`, so a caption gets the same noise in every run and for both models).
Only the guidance and the caption column change between runs.

#### `03b_m3_inputs.ipynb`
Builds the Milestone 3 inputs from the Milestone 1 data without overwriting anything: a copy of the
manifest with an added `caption_longest` column (the longest cleaned caption per image, ties to the lowest
annotation ID, same cleaning as `01_data_prep`), and keyword-rule tags for the 1,000 FID captions
(signage, counting, spatial, people, else other; one `primary` tag per caption). The notebook keeps its
first tagging pass and the review of it as evidence for the final rules. In the FID set 803 of the 1,000
longest captions differ from the first caption and 197 are identical.

- **Writes:** `data/manifest_longest.csv`, `data/caption_tags_m3.csv`, `data/caption_tag_rules.json`
- **Rerunning:** existing files are compared against the fresh run and are not overwritten.

#### `03c_text_embeddings_longest_sd15.ipynb` / `03c_text_embeddings_longest_sd21.ipynb`
Copies of the two `02_text_embeddings` notebooks that embed the longest captions. Three config lines
change: `MANIFEST_NAME = "manifest_longest.csv"`, `CAPTION_COL = "caption_longest"` and
`RESULTS = results/milestone3`. Checkpoints, revisions, seed and the 77-token padding are unchanged; the
end-to-end check and sample generation are removed, since that pipeline was verified in Milestone 1.

- **Input:** `data/manifest_longest.csv` (from `03b_m3_inputs`)
- **Writes:** `embeddings/text_embeddings_{MODEL_TAG}_caption_longest.pt`,
  `results/milestone3/embedding_config_{MODEL_TAG}_caption_longest.json`,
  `results/milestone3/token_stats_{MODEL_TAG}_caption_longest.csv`
- **Rerunning:** with `OVERWRITE = False` (the default), the existing embedding file is checked against
  the fresh run. Expected output: `matches this run: True`.

#### `06_generate_m3.ipynb`
Generates one run per execution for one model and one setting (`MODEL_TAG` + `RUN_NAME` in the config
cell). Captions are the 1,000 IDs in `data/fid_reference_ids.json`; embeddings are looked up by `image_id`.

| Run name | Guidance | Caption column |
|---|---|---|
| `g3` | 3 | `caption` |
| `g7.5` | 7.5 | `caption` |
| `g15` | 15 | `caption` |
| `long` | 7.5 | `caption_longest` |

Each is run for `sd15` and `sd21`, giving 8 runs. With `SMOKE = True` the first 20 captions are generated
under a `smoke_` tag that never mixes with a full run.

- **Writes (in `results/milestone3/`):** `run_log_<RUN_TAG>.csv`, `config_<RUN_TAG>.json`,
  `completeness_<RUN_TAG>.json`, `preview_<RUN_TAG>.png`, `run_log.csv` (full runs merged), and the
  images in `images/<RUN_TAG>/` (Drive only)
- **Rerunning:** finished images are skipped, so an interrupted run resumes.

#### `06b_rating_sheet.ipynb`
Builds the blind human-rating sheet from the two guidance-7.5 runs: 50 FID captions (10 per caption type,
seed 42; two exclusions recorded in the notebook), each shown with its SD 1.5 and SD 2.1 image on
randomly assigned sides A and B, balanced 5 / 5 within each type. Raters see neither model names nor
caption types. Each rater copies the template to `ratings_<name>.csv`, scores each image against its
caption (2 match, 1 partial, 0 miss) and marks the preferred image (A, B or tie).

- **Writes:** `data/rating_sample_m3.csv`, `data/rating_key_m3.csv` (answer key, opened only after all
  ratings were in), `results/milestone3/rating/rating_booklet_m3.pdf`, `results/milestone3/rating/ratings_template_m3.csv`

#### `07_metrics.ipynb`
Scores the runs and builds the tables and plots. `MODE = "full"` scores the eight `m3_` runs;
`MODE = "smoke"` runs the same code on the 20-image `smoke_` runs (pipeline check only; FID and KID are
not meaningful at 20 images).

- **Metrics** (torch-fidelity 0.3.0): FID and KID against the 1,000 real images in `processed_512/`,
  Inception Score as mean ± SD over 10 splits, CLIP score with the Milestone 2 scorer.
- **Real references:** CLIP score and Inception Score of the real images, and a real-vs-real noise floor
  (FID and KID between two halves of 500 images).
- **Analyses:** guidance (FID against CLIP score), first against longest caption, and the human-rating
  analysis (agreement, pass rates per model and caption type, correlation with CLIP score).
- **Writes (in `results/milestone3/`):** `clip_scores_<RUN_TAG>.csv`, `metrics_results.csv`, `metrics_smoke.csv`,
  `metrics_real_reference.json`, `metrics_noise_floor.json`, `run_log_scored.csv`, `main_table.csv`,
  `main_table.md`, `first_vs_longest.csv`, `first_vs_longest_identical_ids.csv`, `rating_summary.csv`,
  `plot_fid_vs_clip.png`, `plot_first_vs_longest.png`, `plot_rating_analysis.png`
- **Rerunning:** runs already in `metrics_results.csv` are skipped unless `RECOMPUTE = True`. Every run is
  validated before scoring; a run that fails is listed and not scored.

#### `08_category_breakdown.ipynb`
Adds a per-category view to the `07_metrics` results. Joins each run's per-image CLIP scores onto
`run_log.csv` by filename and onto the caption tags by `image_id`, then reports mean CLIP score by run and
caption type, and paired differences within each type (run B minus run A on the same captions) with
standard errors; a difference counts as clear when it exceeds twice its standard error. Raw CLIP means are
not compared between types, since a caption's score depends on its wording.

| Comparison | Score |
|---|---|
| Guidance 3 → 7.5, each model | `clip_score` |
| Guidance 7.5 → 15, each model | `clip_score` |
| SD 1.5 → SD 2.1 at guidance 7.5 | `clip_score` |
| First → longest caption, each model (all 1,000 and the 803 changed captions) | `clip_first` |

- **Writes (in `results/milestone3/category/`):** `clip_by_category.csv`, `clip_delta_by_category.csv`,
  `clip_delta_long_changed.csv`
- **Rerunning:** only fully scored runs (1000/1000) are included. Runs on CPU.

#### `src/track_runs.py`
Checks the eight runs against the plan: planned against complete, settings matching the plan, and both
models using the same caption IDs. Reads `completeness_<RUN_TAG>.json`, `config_<RUN_TAG>.json` and
`run_log_<RUN_TAG>.csv`.

- **Run:** `python src/track_runs.py`
- **Writes:** `results/milestone3/tracker.csv`

### Final demo

#### `10_demo_app.ipynb`
A Gradio app for live prompts. Generates with SD 1.5, SD 2.1-base or both side by side, using the same pinned
checkpoints, DDIM sampler and seed rule as Milestone 3, and shows each image with its CLIP score, where that score
falls among the model's 1,000 evaluated images, and the generation time. A live panel shows the pipeline stages
(encode → denoise → decode → safety check → score) while each image is made. SD 1.5's safety checker runs on both
models' outputs for live prompts.

![Demo app](results/demo/app_screenshot.png)

- **Settings in the app:** model (SD 1.5, SD 2.1-base or both), guidance scale, DDIM steps (10–50), seed or
  random seed. Defaults match Milestone 3: guidance 7.5, 30 steps. Requests run one at a time.
- **Launch:** open your own Drive copy, set the runtime to T4, Restart session and Run all (about 3–4 minutes),
  then open the `gradio.live` link printed under the app cell. The link works only while the notebook runs.
  Start it about 10 minutes before presenting, and click one example to check it works.
- **Checks in the notebook:** the saved-embedding path reproduces the Milestone 3 image exactly (max pixel
  difference 0), the live-prompt path is visually identical (mean difference under 2 of 255), and the CLIP scorer
  matches `07_metrics` exactly.
- **Writes:** `results/demo/demo_log.csv` (one row per image) and `results/demo/images/` (Drive only, not committed).

### Checks each run should pass

| Notebook | Check | Expected |
|---|---|---|
| 01 | Manifest | identical to the saved one |
| 02 | Shapes | `[2000, 77, 768]` (SD 1.5) / `[2000, 77, 1024]` (SD 2.1) |
| 02 | Truncation | 0 / 2000 captions over 77 tokens |
| 02 | Saved embeddings | match the fresh run (`allclose = True`) |
| 02 | End-to-end | images from saved embeddings are visually identical to images from the prompt string |
| 03 | Prompt and FID sets | unchanged from the saved files |
| 04 | Completeness | `planned 210 \| missing images 0 \| missing log rows 0 \| setting mismatches 0` |
| 04 | Baseline vs Milestone 1 | baseline images repeat the Milestone 1 samples (mean pixel difference a few units of 255) |
| 05 | CLIP scorer | each real image matches its own caption better than another's (10 / 10) |
| 05 | Scoring | 420 rows, none without a score |
| 03b | First-caption rule | reproduces `manifest.csv` exactly (2000 / 2000) |
| 03c | Shapes | `[2000, 77, 768]` (SD 1.5) / `[2000, 77, 1024]` (SD 2.1), no NaNs |
| 03c | Truncation | 0 / 2000 longest captions over 77 tokens (longest: 52 tokens) |
| 03c | Saved embeddings | match the fresh run (`matches this run: True`) |
| 06 | Completeness | `COMPLETE: <RUN_TAG> (1000/1000 images)`: no missing, duplicate, mismatched or blank images |
| 06 | Saved vs fresh embeddings | cosine 1.00000 for the test captions and the empty prompt |
| 06 | Full run vs smoke run | the first 20 images match the smoke images (max pixel difference 0.000) |
| 06 | Identical captions | for the 197 captions where first = longest, the `long` images equal the `g7.5` images (max pixel difference 0) |
| 06b | Rating sheet | 50 unique captions, 10 per type, 5 / 5 sides within each type |
| 07 | Validation | all 8 runs validated and scored (8/8) |
| 08 | Scored runs | every included run has 1000 / 1000 scored images |
| 09 | Milestone 3 results | 5 highest and lowest images per model, from `clip_scores_m3_*_g7.5.csv` |
| 10 | Reproduces Milestone 3 | (A) max pixel difference 0; CLIP score equals the 07 file |
| 10 | Safety checker | 8 / 8 normal test prompts not flagged; check adds under 0.2 s |
| 10 | Memory | about 6 GB allocated with both pipelines, the CLIP scorer and the safety checker loaded (T4: 15.6 GB) |
| track_runs | Tracker | 8 / 8 COMPLETE, same caption IDs for both models in every pair |

Regenerating all 210 Milestone 2 SD 2.1 images in a second session gave pixel-identical images and
identical CLIP scores; only the time per image changed (about 9%), so timings are compared within a
session only.

## Results

### Milestone 1
Stored in `results/milestone1/`:

- `example_pairs.png`: six sample image–caption pairs from the manifest
- `grid_sd15_caption.png`, `grid_sd21_caption.png`: real vs generated images for the five test prompts
  (image IDs 1761, 97924, 25181, 3661, 5600: counting, people and action, spatial relation, simple
  scene, two separate objects)
- `e2e_diffmap_sd15_caption.png`, `e2e_diffmap_sd21_caption.png`: where generation from saved embeddings
  differs from generation from the prompt string
- `embedding_config_*_caption.json`: checkpoint, revision, library versions, encoder and token statistics
- `token_stats_*_caption.csv`: per-caption token count and truncation flag

Individual generated samples (`sample_*.png`) are kept on Drive only; each also appears in a grid.

### Milestone 2
Stored in `results/milestone2/`:

- `Milestone2_Report.pdf`: the submitted report (setup, method, results, early samples, generation log)
- `run_log.csv`: generation log, 420 rows, one per image; per-model logs in `run_log_m2_*_v1.csv`
- `summary_by_setting.csv`: the log aggregated by model and setting
- `config_m2_*_v1.json`, `clip_scorer.json`, `clip_scores_m2_*_v1.csv`: run settings, scorer and per-image scores
- `plot_clip_vs_guidance.png`, `plot_quality_time_vs_steps.png`: the two sweeps
- `baseline_grid_m2_*_v1.png`, `prompt_set_m2.png`: baseline images per model and the real images
- `submission/`: the two early-sample strips and the 10 images in them

Milestone 2 used seed 42 for every image; Milestone 3 uses per-image seeds, so images are not
pixel-comparable between the two milestones.

### Milestone 3
Stored in `results/milestone3/`:

- `Milestone3_Report.pdf`: the submitted report (setup, method, results, caption types, gallery, generation log)
- `run_log.csv`: generation log, 8,000 rows, one per image; per-run logs in `run_log_<RUN_TAG>.csv`
- `config_<RUN_TAG>.json`, `completeness_<RUN_TAG>.json`, `preview_<RUN_TAG>.png`: settings, completeness
  result and the first 10 images of each run (including the `smoke_` runs)
- `embedding_config_*_caption_longest.json`, `token_stats_*_caption_longest.csv`: longest-caption embedding runs
- `tracker.csv`: planned against complete for the 8 runs
- `metrics_results.csv`, `main_table.csv`, `main_table.md`: FID, KID, Inception Score and CLIP score for each
  run; `metrics_real_reference.json`, `metrics_noise_floor.json`: real-image references and the real-vs-real
  floor; `metrics_smoke.csv`: smoke-test scores
- `first_vs_longest.csv`, `first_vs_longest_identical_ids.csv`: first against longest caption, and the 197
  prompts where they are identical
- `rating/`: blind rating booklet, template and the raters' files; `rating_summary.csv`: agreement, pass
  rates, preference and correlation with CLIP score
- `category/`: `clip_by_category.csv`, `clip_delta_by_category.csv`, `clip_delta_long_changed.csv`
- `plot_fid_vs_clip.png`, `plot_first_vs_longest.png`, `plot_rating_analysis.png`: the three plots

Main results (1,000 images per run, against the 1,000 real images; KID in units of 10⁻³):

| Model | Run | FID | KID | Inception Score | CLIP score |
|---|---|---|---|---|---|
| SD 1.5 | g3 | 63.77 | 1.36 | 23.58 | 30.49 |
| SD 1.5 | g7.5 | 66.59 | 4.73 | 23.91 | 31.28 |
| SD 1.5 | g15 | 69.68 | 6.30 | 23.03 | 31.51 |
| SD 1.5 | long (7.5) | 64.94 | 4.33 | 24.22 | 31.50 |
| SD 2.1-base | g3 | 63.38 | 1.95 | 23.07 | 30.62 |
| SD 2.1-base | g7.5 | 66.35 | 5.32 | 23.97 | 31.29 |
| SD 2.1-base | g15 | 70.20 | 6.86 | 22.59 | 31.43 |
| SD 2.1-base | long (7.5) | 65.76 | 4.89 | 23.86 | 31.62 |
| Real images | reference | – | – | 22.90 | 30.26 |
| Real vs real (500 / 500) | noise floor | 99.71 | 0.05 | – | – |

The real-vs-real FID is computed on 500-image halves and FID is biased upward at small samples, so it is
not comparable with the 1,000-image run FIDs; FID is compared between runs only.

Human ratings (four raters, 50 captions, 10 per caption type; strict pass = score 2, match):

| Model | Overall (weighted) | Counting | Spatial | People | Signage | Other |
|---|---|---|---|---|---|---|
| SD 1.5 | 60.9% | 65.0% | 62.5% | 52.5% | 30.0% | 67.5% |
| SD 2.1-base | 71.7% | 72.5% | 55.0% | 67.5% | 25.0% | 82.5% |

- **Guidance:** raising guidance from 3 to 15 raises CLIP score and worsens FID for both models. In CLIP score,
  guidance 3 → 7.5 helps every caption type clearly (+0.80 ± 0.07 SD 1.5, +0.66 ± 0.06 SD 2.1); 7.5 → 15 adds a
  small overall gain (+0.23 ± 0.06, +0.15 ± 0.05).
- **Models:** at guidance 7.5 the two models are indistinguishable on FID (66.59 and 66.35) and CLIP score
  (31.28 and 31.29; paired difference +0.003 ± 0.073, no caption type differs clearly).
- **Longest caption:** lowers FID for both models (to 64.94 and 65.76) and lowers CLIP score against the first
  caption (by 3.72 ± 0.15 and 3.57 ± 0.14 on the 803 changed captions), as expected for images that show detail
  the first caption does not mention.
- **Human ratings:** agreement is fair to moderate (Fleiss' κ 0.37, mean pairwise weighted κ 0.50); the weighted
  strict pass rate leans toward SD 2.1-base, but the interval on the difference reaches zero; human score and CLIP
  score are essentially uncorrelated (Spearman 0.07). One rating pair was not blind for at least one rater;
  leaving it out changes no result.
- **Metric limits:** CLIP score rewards garbled text: signs with misspelled lettering are among both models'
  highest-scoring images, while raters found signage the hardest caption type.
- **Caption types:** signage is the weakest type for both models in the human ratings and shows the largest
  CLIP effects in every comparison, but rests on 28 captions (10 in the ratings).

### Final demo
Stored in `results/demo/`:

- `app_screenshot.png`: the app with a side-by-side result

The demo log and images from live prompts stay on Drive and are not committed.

## Data and large files

Images and embeddings are not stored in this repo. They live on Google Drive and can be regenerated
by running the notebooks.

| File | Size | Location |
|---|---|---|
| `data/processed_512/` | 2,000 PNGs, 512×512 | <https://drive.google.com/drive/folders/1xVKOTaHNhwKxA3evtWOuCRykhnaNRFEL?usp=drive_link> |
| `embeddings/text_embeddings_sd15_caption.pt` | 2000×77×768, fp16, ~236 MB | <https://drive.google.com/file/d/1fI-lKd30xSl6aw_Qo8Gc0ruHwRw4tbXJ/view?usp=drive_link> |
| `embeddings/text_embeddings_sd21_caption.pt` | 2000×77×1024, fp16, ~315 MB | <https://drive.google.com/file/d/1elwu75heCKvm4fYQqzOIxI07avkxgeFc/view?usp=drive_link> |
| `embeddings/text_embeddings_sd15_caption_longest.pt` | 2000×77×768, fp16, ~236 MB | <https://drive.google.com/file/d/1-9RIzmNcYURMf8OqFXmM7AKzJtUXo8ub/view?usp=drive_link> |
| `embeddings/text_embeddings_sd21_caption_longest.pt` | 2000×77×1024, fp16, ~315 MB | <https://drive.google.com/file/d/1teIPTtNKbQpG8_EzjBovJuiw2vTNOp6C/view?usp=drive_link> |
| `results/milestone2/images/` | 420 PNGs, 512×512 (210 per model) | <https://drive.google.com/drive/folders/10HhBUZYjT8WpyO17np3HQuW2jyM_O8Vo?usp=drive_link> |
| `results/milestone3/images/` | 8,000 PNGs, 512×512 (8 runs × 1,000) | <https://drive.google.com/drive/folders/1F56KagtgZbidzIIDmMUHT0xdqwxLdfl3?usp=drive_link> |

Embeddings are stored in the same row order as `manifest.csv` and include the `image_id` list, the
empty-prompt embedding for classifier-free guidance, the checkpoint and the revision.

## Dataset
COCO 2017 validation captions and images ([cocodataset.org](https://cocodataset.org)), used under the
COCO terms of use.
