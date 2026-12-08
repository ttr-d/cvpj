# High-frequency skip for AesFA — results (2026-12-08)

## Summary

AesFA turns street video into paintings, but it loses small letters. Its bottleneck works at low resolution, so thin strokes get washed out. We added two small trainable skip connections, plus LoRA, to a frozen AesFA (245k trainable parameters in total). The skips carry fine letter strokes around the bottleneck. We tested this in the team's own pipeline: 6 DSText street clips × 6 paintings, read by RapidOCR. Readability is 1-NED; higher is better.

![Skip architecture](1_slides/01_skip_architecture.png)

> **Definitions**
> - **Readability (1-NED)**: 1 minus the normalised edit distance between the OCR text and the ground truth. 1.0 means a perfect read.
> - **Word accuracy**: share of words that OCR reads exactly right.
> - **Small text**: readability of text under 32 px tall only.
> - **Text flicker (tw_txt)**: how much text regions flicker between frames. Lower is better.
> - **Change inside / outside text (d_in / d_out)**: how far the output is from plain AesFA, inside and outside text boxes. Lower means closer to the painting look.

## 1. Main results

Mean over 6 paintings × 6 clips (36 videos).

| Method | Readability (1-NED) | Word accuracy | Small text | Text flicker ↓ | Change inside text ↓ | Change outside text ↓ |
|---|---|---|---|---|---|---|
| AesFA (no repair) | 0.485 | 20.8% | 0.258 | 13.2 | 0 | 0 |
| AesFA + M2g (team) | 0.812 | 53.7% | 0.774 | 12.6 | 5.8 | 0 |
| AesFA + synthetic skip + M2g | 0.863 | 65.8% | 0.853 | 11.0 | 16.1 | 5.1 |
| **AesFA + real-text skip v2 + M2g** | **0.883** | **68.4%** | **0.888** | **10.6** | 22.6 | 10.7 |
| Original video (upper bound) | 0.916 | 77.1% | 0.943 | 6.3 | – | – |

![Results comparison](1_slides/02_results_comparison.png)

## 2. Without a text detector (skip alone)

Here there is no OCR, no text detector and no M2g repair. Only the skip model runs.

| Method | Readability (1-NED) | Word accuracy | Small text |
|---|---|---|---|
| AesFA | 0.485 | 20.8% | 0.258 |
| AesFA + synthetic skip | 0.781 | 55.3% | 0.721 |
| **AesFA + real-text skip v2** | **0.858** | **64.2%** | **0.849** |

This matters for the phone. The skip alone needs no OCR or detector, and it still reads better than the team's M2g (0.858 vs 0.812).

## 3. Win counts

- Synthetic skip + M2g beats team M2g on **35/36** clips.
- Real-text v2 + M2g beats team M2g on **35/36** clips.
- Real-text v2 + M2g beats synthetic skip + M2g on **27/36** clips, and is better on **all 6 paintings**.
- That includes the 4 paintings not used to pick the checkpoint: **0.891 vs 0.877**.

## 4. Trade-off: readability vs. style

- The skip pulls text back toward the photo. So the output changes more than plain AesFA does. That is the style cost.
- Real-text v2 reads best, but on some paintings it loses much of the style across the whole frame, not just around signs. On The Great Wave it looks like a tinted, lightly hatched photo; on Composition VII the two are nearly identical. It also leaves faint colour fringes on letter edges.
- **Synthetic skip = more balanced and still painterly. Real-text v2 = most readable, but weaker style on some paintings.**
- Side-by-side: `2_gifs/05_synth_vs_real.gif` and `2_gifs/06_synth_vs_real_full.gif`.

![Close-ups](1_slides/03_closeups_skip_vs_m2g.png)

## 5. Compared with the team's other methods

- **M4g** (photo-patch guided filter, needs a detector) scores **0.893**, with change inside text **10.0**. It reads slightly better than ours and changes less inside text.
- But the team's report treats M4 as a "pasted photo patch" upper bound for readability, not as a style method.
- Our edge: we work **without a text detector** (0.858). M4g cannot.

## 6. What we learned training on real text

- The first real-text run trained too long at a high learning rate. It got **0.815**, worse than the synthetic skip.
- Readability fell steadily with training while the training loss kept improving. **So pick checkpoints by OCR score, not by loss.**
- The fixed run (wider masks, text weight 30, brightness term, LR 3e-4) was best at **step 250**, about one pass over the data.

## 7. Path to a phone demo

- The team has an iOS hand-off package: one TorchScript model per painting, Core ML conversion planned, no app yet.
- The skip model exports the same way: bake in the style codes and skip statistics, and merge most of the LoRA.
- Using the skip alone, we could drop the Vision OCR + M2g port entirely.

## 8. Next steps

- Add a colour (chroma) term to the loss to remove the fringes.
- Try checkpoints earlier than step 250, or a lower learning rate.
- Export to Core ML and time it on an iPhone.

## What's in this folder

> **Note:** all images, GIFs and videos below (except `05`/`06`/`synth_vs_real`, which compare synthetic vs real-text v2) show the **synthetic skip**. The bar chart `02_results_comparison` also shows the synthetic skip (0.863), not real-text v2 (0.883).

**1_slides/** — ready-to-paste slide images
- `01_skip_architecture.png` / `.svg` / `.pdf` — diagram of AesFA with the two skips and LoRA.
- `02_results_comparison.png` / `.svg` — bar chart of the main results.
- `03_closeups_skip_vs_m2g.png` — text close-ups, team M2g vs skip + M2g.
- `04_fullframe_skip_vs_m2g.png` — full frames, team M2g vs skip + M2g.

**2_gifs/** — for Google Slides (all under 15 MB)
- `01_main_2x2_greatwave_compvii.gif` — 2×2: AesFA + M2g vs AesFA + skip + M2g, Great Wave and Composition VII, with OCR scores.
- `02_wide_with_original_and_style.gif` — same, plus the original clip and the painting in each row.
- `03_hard_clips_A_greatwave_compvii.gif` — hard clips (department store, crêpe menu), M2g vs skip + M2g.
- `04_hard_clips_B_grandejatte_starrynight.gif` — hard clips (Grande Jatte pizza board, Starry Night opening-hours sign), M2g vs skip + M2g.
- `05_synth_vs_real.gif`, `06_synth_vs_real_full.gif` — synthetic vs real-text skip.
- `07_lai_main.gif` — the team's Lai temporal network (360×640, after M2g) applied on top: AesFA + M2g + Lai vs AesFA + skip + M2g + Lai, Great Wave and Composition VII (Video_142), with OCR scores.
- `08_lai_hard.gif` — same Lai comparison on the hard clips (Great Wave department store, Composition VII crêpe menu).

**3_videos/** — higher-quality MP4s
- `01_main_2x2_greatwave_compvii.mp4` — MP4 of GIF 01.
- `02_hard_clips_all4.mp4` — all 4 hard clips in one video (GIFs 03 + 04).
- `zoom_<painting>_<clip>.mp4` (4 files) — unlabelled 2×2 zoomed crops: top-left original, top-right AesFA (no repair), bottom-left AesFA + M2g (team), bottom-right AesFA + synthetic skip + M2g.
- `synth_vs_real.mp4`.
- `lai_all.mp4` — all 4 Lai comparison rows (GIFs 07 + 08) in one video, 640×360 panels.

**4_tables/** — full metric tables, per painting
- `v1_synthetic_skip_tables.md` — synthetic skip (S0) and first real-text run (S1) vs team M2g; all metrics.
- `v2_realtext_full_all_paintings.md` — real-text v2 vs the rest, all 6 paintings, with M2g.
- `v2_realtext_no_detector_m0.md` — skip alone (no detector), all variants.
- `v2_realtext_selection_paintings.md` — v2 readability by checkpoint step on the 2 selection paintings.
- `v1_realtext_checkpoint_diagnostic.txt` — first real-text run at several checkpoints (shows the "longer training = worse" effect).

**5_weights/** — skip + LoRA checkpoints (about 1 MB each)
- `synthetic_skip.pth` — skip trained on synthetic text.
- `realtext_skip_v2_step250.pth` — skip trained on real text, v2, step 250.
- `HOW_TO_LOAD.txt` — how to load them.

## Data and attribution

Video frames are from DSText V2 (Zenodo record 10010840), licensed CC-BY-4.0. Paintings are public-domain works used by the team pipeline.
