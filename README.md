<<<<<<< HEAD
# The Predictability Trap

**Passing Pattern Predictability and Turnover Vulnerability in Football Using Machine Learning**

CSE490D: Introduction to Football Data and Analytics
Department of Computer Science and Engineering, BRAC University
Poster presentation: Tuesday, 22 December 2026

---

## 1. What this project asks

Every football team has a recognisable passing style. Coaches repeat patterns
because patterns work. This project asks whether that repetition has a price:

> **Does higher passing pattern predictability correspond to greater turnover
> vulnerability in football?**

The hypothesis we set out to test was H1: predictability is *positively*
associated with turnover vulnerability.

**The answer from this data is no.** The measured association is weak and
slightly negative (point-biserial `r = -0.0154`, `p = 0.0288`). The poster and
all supporting documents report this honestly, and treat the finding as a
legitimate scientific outcome rather than a failed experiment. See
section 9 ("What the results do and do not support").

---

## 2. Headline results

Every number below is read directly from the files in `outputs/`, which are
produced by the scripts in section 5. Nothing is typed by hand.

| Quantity | Value | Source file |
|---|---|---|
| Matches | 98 | `outputs/dataset_stats.json` |
| Teams | 45 | `outputs/dataset_stats.json` |
| Possessions | 16,070 | `outputs/dataset_stats.json` |
| Cleaned passes | 106,970 | `outputs/dataset_stats.json` |
| Turnover rate | 7.639 % | `outputs/dataset_stats.json` |
| Pass completion rate | 87.934 % | `outputs/dataset_stats.json` |
| RF next-pass top-1 / top-3 accuracy | 0.1642 / 0.3898 | `outputs/experimental_results.csv` |
| Most-frequent-class baseline (Task A) | 0.0375 | `outputs/experimental_results.csv` |
| Historical-transition baseline (Task A) | 0.0893 | `outputs/experimental_results.csv` |
| Turnover ROC-AUC (logistic / RF) | 0.9498 / 0.9496 | `outputs/experimental_results.csv` |
| RF PR-AUC / F1 / Brier | 0.5973 / 0.6145 / 0.0720 | `outputs/experimental_results.csv` |
| Turnover rate by predictability tertile (L/M/H) | 0.877 % / 0.416 % / 0.609 % | `outputs/relationship_summary.json` |
| High-minus-Low difference | -0.29 pp, 95 % CI [-0.613, -0.001] | `outputs/relationship_summary.json` |
| Point-biserial `r`, `p` | -0.0154, 0.0288 | `outputs/relationship_summary.json` |
| Spearman `rho`, `p` | -0.0186, 0.008056 | `outputs/relationship_summary.json` |
| Calibrated simulation `k` | -0.0041 | `outputs/simulation_results.csv` |

---

## 3. Project structure

```
poster490hrithik/
├── README.md                      <- you are reading this
├── Final_Submission_Checklist.txt <- pre-submission checklist
│
├── config.py                      Shared constants: pitch geometry, zone grid,
│                                  turnover window, seed, colour palette
├── data/
│   └── download_statsbomb.py      Downloads the 98 match files from StatsBomb
├── feature_engineering.py         Cleans raw events -> pass-level feature table
├── eda_analysis.py                Exploratory analysis + EDA figures
├── ml_implementation.py           Task A and Task B models, metrics, comparison
├── simulation.py                  Monte Carlo scenario analysis
├── make_model_figures.py          Model comparison / simulation figures
├── build_documents.py             Builds Viva_Preparation.pdf and
│                                  Presentation_Script.pdf from outputs/
│
├── outputs/                       Authoritative results (generated)
│   ├── dataset_stats.json
│   ├── experimental_results.csv
│   ├── relationship_summary.json
│   ├── passes_featured.parquet / .csv
│   ├── passes_with_predictability.parquet
│   ├── predictability_groups.csv
│   ├── feature_importance.csv
│   ├── simulation_results.csv
│   └── simulation_counterfactual.csv
│
├── Figures/                       EDA figures produced by eda_analysis.py
├── CSE490D_Poster/                <- the poster itself
│   ├── poster.tex                 Main source (edit this)
│   ├── researchposter.cls         Official BRAC poster class (unmodified)
│   ├── researchposter.cls.bak     Backup of the class
│   ├── bracu_logo.pdf             Official logo
│   ├── figures/                   Figures actually included in the poster
│   └── poster.pdf                 Compiled poster
│
├── Final_CSE490D_Poster.pdf       Submission copy of the poster
├── Viva_Preparation.pdf           52 viva questions with answers (English + Bangla)
├── Presentation_Script.pdf        30 s / 1 min / 3 min speaking script
├── References.txt                 Verified references with DOIs
├── Verified_References.bib        BibTeX version of the same references
└── CSE490D_Overleaf_Project.zip   Overleaf-ready project archive
```

---

## 4. Dataset

**Source:** StatsBomb Open Data
<https://github.com/statsbomb/open-data> — licence CC BY-NC-SA 4.0, attribution
to StatsBomb is required and is given on the poster.

**Competitions and seasons used**

| Competition | Season |
|---|---|
| La Liga | 2018/2019 |
| La Liga | 2020/2021 |
| Ligue 1 | 2022/2023 |

La Liga 2018/2019 is kept because the base paper (Garrido et al., *Scientific
Reports* 10:19735, 2020) analysed exactly that season, so our numbers are
directly comparable with theirs. The other two competitions provide
out-of-sample validation.

**Unit of analysis:** one row = **one pass** (after cleaning).

**Cleaning pipeline** (all counts are produced by `feature_engineering.py`):

| Stage | Rows |
|---|---|
| Raw extracted pass rows | 111,126 |
| Removed: row outside own possession | -4,141 |
| Removed: null pass event | -15 |
| Removed: duplicates | 0 |
| Removed: missing origin or destination | 0 |
| **Final cleaned pass table** | **106,970** |

A row is also removed when its coordinates fall outside the 120 m x 80 m pitch,
and passes that are not open-play or counter-attack team passes are excluded so
that set pieces and throw-ins do not distort the passing model.

**Pitch zoning:** the pitch is divided into a 10 x 5 grid, giving **50 zones**
(`config.py`: `GRID_COLS = 10`, `GRID_ROWS = 5`).

---

## 5. Reproducing the results

### Requirements

Python 3.10 or newer, plus:

```
pandas  numpy  scipy  scikit-learn  matplotlib  pyarrow  reportlab
```

Install with:

```bash
pip install pandas numpy scipy scikit-learn matplotlib pyarrow reportlab
```

### Run order

Run the scripts in this order from the project root. Each one reads the
previous stage's output, so the order matters.

```bash
# 1. Download the 98 StatsBomb match files (~ tens of MB, needs network)
python data/download_statsbomb.py

# 2. Clean the raw events and build the pass-level feature table
#    -> outputs/passes_featured.parquet, outputs/dataset_stats.json
python feature_engineering.py

# 3. Exploratory data analysis
#    -> Figures/fig1..fig9, outputs/dataset_stats.json
python eda_analysis.py

# 4. Train and evaluate the models
#    -> outputs/experimental_results.csv, outputs/relationship_summary.json,
#       outputs/passes_with_predictability.parquet,
#       outputs/predictability_groups.csv, outputs/feature_importance.csv
python ml_implementation.py

# 5. Monte Carlo scenario analysis
#    -> outputs/simulation_results.csv, outputs/simulation_counterfactual.csv
python simulation.py

# 6. Model comparison and simulation figures
#    -> Figures/fig7_model_comparison.pdf, Figures/fig8_simulation.pdf
python make_model_figures.py

# 7. Rebuild the viva and presentation documents from outputs/
python build_documents.py
```

**Everything is seeded.** `config.py` sets `SEED = 42`, which the data split
and every model use, so repeated runs reproduce the same numbers.

### Data leakage prevention

Two rules are enforced throughout and are worth stating during the viva:

1. **Every feature is computed from information available strictly before the
   pass.** Network statistics, transition probabilities and repeat counts are
   built only from passes that have already happened.
2. **The split is by match, not by pass.** The 98 matches are split 75/25 into
   training and test sets, so the model is always evaluated on matches it has
   never seen (24 held-out matches, 19,998 test passes for Task A, 23,178 for
   Task B). Splitting by pass would leak match-level information.

---

## 6. Compiling the poster

### Locally

The poster uses the official `researchposter.cls`, which requires a full
TeX Live installation (MiKTeX also works, but TeX Live is what was used here).

```bash
cd CSE490D_Poster
pdflatex poster.tex     # first pass
pdflatex poster.tex     # second pass resolves the QR code and any references
```

The build is clean: one page, no errors, no overfull boxes, no undefined
references, and a PDF page size of exactly 48 x 24 inches.

### On Overleaf

1. Go to <https://overleaf.com> and create a new project, **Upload Project**.
2. Upload `CSE490D_Overleaf_Project.zip`.
3. The main document is set automatically to `poster.tex`.
4. Click **Recompile**.

**Compiler setting:** the project needs `pdflatex`. If Overleaf asks for a
compiler, choose **pdfLaTeX** — the class does not work with XeLaTeX or
LuaLaTeX. Nothing else needs changing.

**Overleaf package note.** The class loads `graphicx`, `xcolor`, `tikz`,
`caption`, `qrcode`, `tcolorbox` and `fontspec`-free standard packages. All of
these are included in Overleaf's default TeX Live image, so no extra package
installation is required.

---

## 7. Editing the poster in Overleaf

The poster is one file: `CSE490D_Poster/poster.tex`.

**Structure.** The body is four `\begin{pcolumn} ... \end{pcolumn}` blocks,
one per column, in this order: Column 1 (abstract, literature review,
objectives, dataset), Column 2 (EDA and feature summary), Column 3
(methodology and preliminary results), Column 4 (core analysis, simulation,
discussion, future work).

**Layout rules that matter.**

- The class reports how full each column is at the end of the build, for
  example `researchposter: column 2 is 100 percent full`. If a column
  overflows, shorten the prose in that column — do not reduce the font size.
- Figures live in `CSE490D_Poster/figures/` and are included with
  `\includegraphics[width=...]{figures/<name>.pdf}`. Keep them as vector PDF.
- The final text scale is `textscale=0.58` in the `\documentclass` options.
  Change it only if the instructor asks, and re-check that all four columns
  still fit.
- Table columns are `tabularx` with `X` for the label column, so text wraps
  instead of overflowing. Do not replace `tabularx` with `tabular` in a way
  that removes the `X` column.

**The footer band** is filled by four class fields: `\references`,
`\acknowledgements`, `\contact`, and the title-band fields `\title`,
`\course`, `\author`, `\institute`, `\subtitle`, `\logoleft`, `\logoright`,
`\qrlink`, `\qrcaption`. The ten IEEE references are set in two `multicols`
sub-columns to keep the band shallow, which is what gives the four text
columns their vertical room.

---

## 8. The one thing you must edit before submitting

Three values in `CSE490D_Poster/poster.tex` cannot be derived from the project
files, because they describe the people and the hosting location rather than
the research. They are all collected in one marked block near the top of the
file, just under the title band.

Open `CSE490D_Poster/poster.tex` and search for **"SUBMISSION STEP 1 of 1"**.

```latex
\newcommand{\TeamMemberOne}{[TEAM MEMBER 1]}   % -> Name (Student ID)
\newcommand{\TeamMemberTwo}{[TEAM MEMBER 2]}
\newcommand{\TeamMemberThree}{[TEAM MEMBER 3]}
\newcommand{\TeamMemberFour}{[TEAM MEMBER 4]}
\newcommand{\RepositoryURL}{https://github.com/REPLACE-ME/cse490d-predictability-trap}
```

Then update the **QR code line**, which is a few lines further down and is
deliberately written as a literal argument:

```latex
\qrlink{https://github.com/REPLACE-ME/cse490d-predictability-trap}
```

> **Why is the QR line not a macro?** The official class stores the `qrlink`
> field with `\csname`, which mangles a value that arrives through another
> macro — the underscore in the URL would be silently dropped and the QR code
> would encode a broken address. Passing the URL literally keeps it
> byte-exact. If you edit the URL, edit it in **both** places, and recompile
> twice so the QR code is regenerated.

After editing, recompile with `pdflatex poster.tex` **twice** and confirm the
author line and the footer contact block both show the new names.

---

## 9. What the results do and do not support

**Supported by the data.**

- Passing behaviour is learnable: the random forest reaches 0.1642 top-1
  accuracy at predicting the next pass zone against a 0.0375 majority
  baseline and a 0.0893 historical-transition baseline. Top-3 accuracy is
  0.3898.
- Turnover risk is strongly predictable: ROC-AUC 0.9496 for the random forest
  and 0.9498 for logistic regression, against a 0.50 chance baseline.
- The association between predictability and turnover is weak and slightly
  negative, and is statistically detectable but practically negligible:
  `r = -0.0154`, and the High-minus-Low difference is -0.29 percentage points
  with a bootstrap 95 % CI of [-0.613, -0.001].
- The Monte Carlo scenario analysis reproduces the flat relationship: the four
  scenarios differ by roughly four thousandths of a percentage point, and
  forcing `k > 0` to assume H1 still moves the rate only from 0.670 % to
  0.674 %.

**Not supported, and not claimed.**

- H1 — that predictability is positively associated with turnover
  vulnerability — is **not supported** by this data. The measured direction is
  the opposite, and is small.
- No causal claim is made. This is observational event data.
- No claim is made that an opponent actually anticipated a pass. The
  predictability measure captures how concentrated the passing distribution
  is, not how exploitable it is to a specific opponent.

**Most likely explanation.** Our predictability score measures concentration
of the passing distribution. Concentration is not the same as exploitability:
a team may be highly concentrated because it holds the ball in one area, or
because it plays in a settled structure, rather than because its next pass is
guessable. Turning predictability into genuine opponent-exploitable signal
would need opponent-aware features, which event data alone does not provide.

**Known limitations.**

- Event data records the ball, not the players off the ball, so pressure is
  approximated from the event stream rather than measured.
- No tracking data, so off-ball positioning and defensive shape are absent.
- Three competitions across three seasons; a league's tactical differences
  are not modelled.
- The turnover label uses a three-event forward window, which is a
  simplification of real possession-ending events.

---

## 10. Viva preparation

`Viva_Preparation.pdf` contains 52 questions grouped by topic, each with a
short English answer and a Bangla (Banglish) explanation. It also includes a
30-second introduction, a 1-minute explanation, a 3-minute presentation
script, a section-by-section poster guide, and a glossary of the technical
terms.

The Bangla text is rendered with the **Kalpurush** TrueType font, which is
installed with Windows. If you rebuild the document on a machine without
that font, `build_documents.py` looks for `vrinda.ttf` and `Nirmala.ttf` as
fallbacks and raises a clear error if none is found.

`Presentation_Script.pdf` contains the speaking script on its own, with a
one-page table of the numbers you must be able to recall.

---

## 11. References

The poster cites ten references in IEEE style. Full entries with DOIs are in
`References.txt`, and the BibTeX equivalents are in `Verified_References.bib`.
The base paper is Garrido et al., *Scientific Reports* 10:19735 (2020),
DOI `10.1038/s41598-020-76835-3`.

---

## 12. Licence and attribution

StatsBomb Open Data is released under CC BY-NC-SA 4.0. Attribution to StatsBomb
is given on the poster. The event data itself is not redistributed in this
repository; `data/download_statsbomb.py` fetches it from the official
repository.
=======
# CSE490DPROJECT
>>>>>>> 22bd2283686c77a2f2f6a853ce64f890b31167f6
