# Hillstrom email experiment: ASDS Group 11 (EN.553.413/613)

Kevin Hillstrom's 2008 MineThatData experiment randomly sent 64,000 customers a men's email, a
women's email, or no email, and tracked visits, purchases and spend for two weeks.

**Question.** Does matching the email to a customer's past purchases (women's email for women's-only
buyers, men's email for everyone else) raise spend beyond sending the single best email to everyone?
And can learned rules (a lasso and a random forest) do better?

**Answer.** No. Matching earns $1.43 per customer vs $1.42 for the men's email to everyone
(95% CI for the difference [−0.17, +0.20]); the lasso and random forest rules do not beat it either.

## Repository layout

| Path | What it is |
|---|---|
| `Hillstrom.ipynb` | Main analysis: data checks, randomization check, Beta-Binomial conversion, bootstrap spend, matching test, robustness, lasso, sanity checks. Every number on the slides comes from here, and each section names its slide. |
| `figures/` | Charts the notebook saves for the slides |
| `random_forest/` | Random forest analysis (who responds more, and does forest targeting pay?), with its own [README](random_forest/README.md), unit tests and `outputs/` |
| `presentation/` | Slide deck |
| `requirements.txt` | Package versions the committed results were produced with |
| `data/` | Created on first run; the CSV is downloaded, not committed |

## Reproduce everything

Tested with Python 3.14. From the repository root:

```
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

1. **Notebook** (about 1 minute). Open `Hillstrom.ipynb` in Jupyter or VS Code and run all cells, or:
   ```
   python -m nbconvert --to notebook --execute --inplace Hillstrom.ipynb
   ```
   It downloads the data to `data/hillstrom_2008.csv` on first run, rewrites the charts in
   `figures/`, and ends with `All sanity checks passed.`
2. **Random forest** (about 4 minutes):
   ```
   python random_forest/run_random_forest_analysis.py
   ```
   It rewrites `random_forest/outputs/` (charts, CSVs and `results.md` with every number on the
   random forest slides).
3. **Unit tests** (a few seconds):
   ```
   python -m unittest discover -s random_forest -v
   ```

## Why the results reproduce exactly

- **Same data.** Both the notebook and `random_forest/hillstrom_data.py` check the downloaded file's
  SHA-256 and stop with an error if it differs from the file our results came from. They also check
  64,000 rows and no missing values.
- **Fixed seeds.** Every random step (posterior draws, bootstrap, cross-validation folds, forests,
  train/test splits) is seeded.
- **Checks built in.** The notebook's last section tests its key functions against known answers
  (the Beta posterior against a numerical grid, the bootstrap against the textbook interval, the
  weight-3 policy estimator on simulated data). The random forest code has 10 unit tests, including
  recovering a known treatment effect from simulated data.

A fresh clone in a clean environment, with newer numpy, pandas and matplotlib than the pinned
versions, reproduced every printed number in the notebook and the random forest outputs. The
chart PNGs can differ byte for byte across matplotlib versions, but not in content.
