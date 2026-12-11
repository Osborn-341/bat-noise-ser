# Paper source

```
paper/
├── main.tex                 the paper (NeurIPS 2025 style; 4-page main text, references, appendix)
├── neurips_2025.sty         course style file
├── figures/fig1.png         main figure: (a) UA–SNR curves, (b) per-fold band results
├── figures/fig2.png         appendix figure: confusion matrices, band condition
├── tables/table1.tex        main results table (7 rows, footnotesize)
├── tables/appA_full.tex     appendix: full 15-setting sweep
├── tables/appB_perfold.tex  appendix: per-fold UA on three conditions
├── tables/appC_perclass.tex appendix: per-class recall
├── snippets/fig1_include.tex, fig2_include.tex   figure environments + captions
└── make_figures.py          regenerates every figure and table from the result CSVs
```

## Build

```bash
pdflatex main.tex && pdflatex main.tex   # twice: references and page numbers
```

Current state: **7 pages — 4 pages of main text (including figures and tables), then
references, then the appendix.** Verified with MiKTeX 24.4 / pdfTeX 1.40.26; no warnings.

## Revisions applied after the review

| Issue | Fix |
|---|---|
| "broadband change ≤0.5 point" contradicted Table 1 | now states ≤1.2 points, naming white 0 dB 48.4→47.2 |
| Appendix transfer test mixed fold-0 and five-fold numbers | all three figures are fold 0 (38.6 / 40.3 / 44.7), five-fold mean noted separately |
| "We use BAT unmodified" | "independent reimplementation of BAT, held fixed across regimes"; Appendix D lists the open choices |
| 2.9-point clean cost called an "upper bound" | now says the selection protocol differs and part of the gap may reflect it |
| "confidently wrong" | "errors are concentrated on a single predicted class" |
| "the gain does not cross into the spectral domain" | "transfer is weak": 19.1%→23.7% is a real but small gain |
| "the model acquires a prior about where corruption occurs" | "these results suggest…; we do not measure that internal quantity" |
| "randomising prevents specialising" | "reduces the risk", with the design-after-observation limitation stated |
| "removes the first two formants" | "may mask acoustic cues in that band" |
| SNR formula omitted γ in the denominator | γ appears in both the definition and the closed form |
| "three regimes × five test conditions" | "three regimes × fifteen test settings in five condition families" |
| SpecAugment not mentioned | stated that all three regimes share it |
| "numpy front-end" | PyTorch front-end via `torch.stft`; NumPy only for reference checks |
| Domain-wide claims in Related Work | scoped to "the studies we survey" / "in the setting we study" |
| "Appendix 4" | "Table 4 in Appendix A" |
| "reaches 36.9% in all five folds" | "36.9% on average, with every fold improving" |
| References after appendix | moved before the appendix, as requested |

## Second revision (after the per-class / pipeline review)

| Issue | Fix |
|---|---|
| "fear stays at 0.12 and sadness at 0.25" presented recovered values as unchanged | now gives before→after for all four classes (fear 0.2%→12.0%, sadness 0.0%→24.9%) and names fear + neutral (18.5%) as the weakest |
| Claimed "weakest classes are fear and sadness" | neutral (18.5%) is lower than sadness (24.9%); corrected in text and in the Fig. 2 caption |
| "same spec-augmentation and speed/volume settings" | no speed/volume is used; now "same random cropping and mel-branch SpecAugment" |
| Appendix described cross-block attention as concatenating block summaries | rewritten to match the code: channel pooling to c=C/96 groups, blocks as tokens, projection + sigmoid gate averaged over groups |
| Downsampling written as (L+1)/2 | now ⌊(L+1)/2⌋ |
| Abstract/§5 inferred "diffuse uncertainty" from prediction counts | counterfactual removed; only the 88.7% fact remains |
| "The cost is small because total noise exposure is unchanged" | now "with noise probability and SNR distribution held fixed, mean clean UA decreased by 0.67 points" |
| "three gaps" framing across the whole field | Related Work repositioned around UESD and around what we hold fixed |

## Third revision (number consistency)

| Issue | Fix |
|---|---|
| §4.2 compared 52.3% (share of utterances predicted disgust) with 99.5% (disgust *recall*) | both sides now use the share of utterances: 96.6% baseline vs 52.3% MC+BL |
| Abstract gave 23.7% for the narrowband condition without saying at which SNR | now "under a 0.5–1.5 kHz interferer at 0 dB" |
| Fig. 1 caption claimed all regimes lose ground at −5 dB | true for babble only (baseline white noise rises 22.3→23.2); scoped to babble |

## Fourth revision (scope of the selectivity claim)

| Issue | Fix |
|---|---|
| "13.3 points on the narrowband condition against at most 1.2 elsewhere" — "elsewhere" wrongly absorbed the band-limited −5 dB condition, which improves by 8.4 points | now states both narrowband results (13.3 at 0 dB, 8.4 at −5 dB, Appendix A) and restricts the 1.2-point bound to broadband white/babble |
| Abstract said "un-augmented model" although the baseline also uses random cropping and SpecAugment | "the baseline trained without additive noise" |

## Things to fill in before submission

`\author{Your Name (Student ID) ...}` — placeholder. `[preprint]` is kept deliberately.

## Notes for future edits

- The main text is at the 4-page limit. Adding more than ~50 words pushes it to page 5.
- Floats use `[htbp]`. Do **not** switch to `[t]`: with `[t]` alone LaTeX defers both floats and
  the main text spills onto a fifth page.
- Table 1 omits the 20 dB rows to save space; they are in Appendix A.
- Regenerate figures/tables with `python make_figures.py --data <path to>/04_results --out figures`
  (Pillow only; no matplotlib here).
