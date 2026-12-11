# What Broadband Noise Augmentation Leaves Behind

Code, data and paper sources for a study of noise augmentation for speech emotion
recognition. Broadband multi-condition training fixes the white-noise failure of a
BAT-based SER model but leaves narrowband interference unsolved; augmenting with
randomly band-limited noise closes most of that gap at a small clean-speech cost.

**Headline numbers** (CREMA-D, five speaker-disjoint folds, unweighted average recall):

| condition | baseline | multi-condition (MC) | MC + band-limited (MC+BL) |
|---|---|---|---|
| clean | 54.6 | 51.7 | 51.1 |
| white noise, 10 dB | 23.0 | 51.1 | 50.6 |
| 0.5–1.5 kHz, 0 dB | 19.1 | 23.7 | **36.9** |

MC+BL improves the narrowband condition by 13.3 points at 0 dB and 8.4 at −5 dB,
with all five folds improving, while clean UA moves by −0.7 and broadband conditions
by at most 1.2.

## What is here

```
src/            model (BAT), speech frontend, data pipeline, training and evaluation
src/ser/        noise generators, metrics, splits, evaluate_noise.py, evaluate_local.py
tools/          make_splits.py, build_manifest.py, analyze_errors.py, measure_cost.py,
                make_figures.py
tests/          96 unit tests
splits/         crema_5fold.json — the exact speaker-disjoint split used in the paper
results/        noise_eval.csv per regime, results_local.csv, error_analysis.csv
                (per-sample predictions), per_fold/ logs and summaries
paper/          main.tex, figures, tables, and the script that regenerates them
```

**Not included:** audio (obtain CREMA-D from its official source) and model
checkpoints (≈1.6 GB; available on request). Every table and figure in the paper is
regenerated from the CSVs in `results/`.

## Reproducing

```bash
pip install -r requirements.txt

# 0. data: download CREMA-D, then
python tools/build_manifest.py --help          # crop/pad manifest
python tools/make_splits.py --help             # (already shipped as splits/crema_5fold.json)

# 1. train one regime (≈11 min/fold on an RTX PRO 6000)
python src/ser/train.py --fold all --epochs 64 --workers 8 --out results_speech
python src/ser/train.py --fold all --epochs 64 --workers 8 --noise-aug --out results_noiseaug
python src/ser/train.py --fold all --epochs 64 --workers 8 --noise-aug --noise-bands \
    --out results_noiseaug_band

# 2. evaluate
python src/ser/evaluate_noise.py --folds all --runs results_speech results_noiseaug results_noiseaug_band
python src/ser/evaluate_local.py --runs results_speech results_noiseaug results_noiseaug_band

# 3. analysis and figures
python tools/analyze_errors.py --runs results_speech results_noiseaug_band --conditions clean white10 band
python tools/measure_cost.py --ckpt results_noiseaug_band/fold0/best.pt
python paper/make_figures.py --data results --out paper/figures
```

Building the paper: `cd paper && pdflatex main.tex && pdflatex main.tex`.

## Notes on the evaluation protocol

- Noise is applied only to the valid (non-padded) region of each clip.
- Global conditions measure SNR against whole-clip speech power; the central-window
  conditions measure it inside the corrupted window. The two families are therefore not
  comparable in absolute terms.
- Babble is synthesised from the same fold's *training* actors, so these are
  matched-condition results, not tests of generalisation to unseen soundscapes.
- The baseline was validated 64 times per fold and the augmented regimes 22 times; this
  asymmetry is stated in the paper's limitations.

## Citation

```bibtex
@misc{bat_noise_2026,
  title  = {What Broadband Noise Augmentation Leaves Behind: Targeted Band-Limited
            Augmentation for Robust Speech Emotion Recognition},
  author = {<your name>},
  year   = {2026},
  note   = {Course project, DSAA 2012, HKUST(GZ)}
}
```

## Acknowledgements

The model reimplements *BAT: Block and token self-attention for speech emotion
recognition* (Lei, Zhu & Wang, Neural Networks 156:67–80, 2022). Data: CREMA-D
(Cao et al., IEEE TAFFC 5(4), 2014).
