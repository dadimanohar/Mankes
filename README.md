# ManKes

Windows desktop app that cleans a dataset, converts it for the algorithm you chose, scores data quality before and after, and suggests the best algorithm. Bring your own AI key (any OpenAI-compatible API or Anthropic).

## Download for Windows

No Python install needed.

**[Download ManKes Setup 1.0.0](https://github.com/dadimanohar/Mankes/releases/latest/download/ManKes-Setup.exe)**

1. Run `ManKes-Setup.exe`.
2. Open **ManKes** from the Start menu or the desktop shortcut.

Portable copy (unzip and run `ManKes.exe`, no installer): [ManKes-windows.zip](https://github.com/dadimanohar/Mankes/releases/latest/download/ManKes-windows.zip)

## Contributors

- [Dadi Manohar Naidu](https://github.com/dadimanohar)
- [Keshava Harshith](https://github.com/Keshava-369)

See [CONTRIBUTORS.md](CONTRIBUTORS.md).

## Build the .exe (Windows)

Double-click `build.bat` (needs Python 3.11+). Output:

- `dist\ManKes\ManKes.exe`
- `dist\ManKes-windows.zip`
- `dist\ManKes-Setup.exe` if [Inno Setup 6](https://jrsoftware.org/isdl.php) is installed

Pushing a `v*` tag (or running the **Build Windows installer** workflow) builds the same installer on GitHub and attaches it to the release.

## Run from source

```
pip install -r requirements.txt
python main.py
```

## How it works

1. Load data (CSV/TSV/Excel/Parquet/JSON, up to 1 GB).
2. Choose task, target and algorithm.
3. Clean: the AI proposes steps, you tick the ones you approve, Python runs them locally, then re-checks.
4. Prepare: dates, text and categories become numbers suited to the algorithm; scaling where needed.
5. Results: quality before/after, charts, algorithm shortlist, summary. Export cleaned CSV, model-ready CSV, a replayable pipeline (`prepare_pipeline.pkl`), a change log and an HTML report.

The AI never receives your dataset: only column names, types and statistics (sample values only if you opt in). It can only choose from a fixed list of operations; it cannot run code.

Try it with `sample_data/sample_house_prices.csv` (Regression, target `price`).

Tests: `python tests/test_engine.py`
