# ManKes

ManKes is a Windows desktop app that cleans a dataset, converts it for the algorithm you choose, scores data quality before and after, and suggests suitable algorithms. Bring your own AI key (any OpenAI-compatible API or Anthropic).

## Download for Windows

**Latest published GitHub release: v1.0.0**

- **[Download ManKes Setup (published release)](https://github.com/dadimanohar/Mankes/releases/latest/download/ManKes-Setup.exe)**
- [Download the portable Windows version (ZIP)](https://github.com/dadimanohar/Mankes/releases/latest/download/ManKes-windows.zip)

A newer installer named `ManKes-1.0.1-Setup.exe` has been supplied for testing, but it must be published as a v1.0.1 release before it can be linked as the official latest GitHub download. No separate Python installation is required for the published installer.

1. Download `ManKes-Setup.exe`.
2. Run the installer. If Windows displays a security prompt, verify that the file was downloaded from this repository before continuing.
3. Follow the setup instructions.
4. Open **ManKes** from the Start menu or desktop shortcut.

For the portable version, extract `ManKes-windows.zip` and run `ManKes.exe` from the extracted folder.

## Contributors

- [Dadi Manohar Naidu](https://github.com/dadimanohar)
- [Keshava Harshith](https://github.com/Keshava-369)

See [CONTRIBUTORS.md](CONTRIBUTORS.md).

## Build the Windows application from source

Double-click `build.bat` on Windows (Python 3.11+ is required for building). The build outputs are:

- `dist\\ManKes\\ManKes.exe`
- `dist\\ManKes-windows.zip`
- `dist\\ManKes-Setup.exe` (when Inno Setup 6 is installed)

Pushing a version tag such as `v1.0.1` starts the GitHub Actions workflow, which runs the engine tests, builds the Windows application, and publishes the installer and portable ZIP to the GitHub release.

## Run from source

```bash
pip install -r requirements.txt
python main.py
```

## How it works

1. Load data (CSV/TSV/Excel/Parquet/JSON, up to 1 GB).
2. Choose the task, target and algorithm.
3. Clean: the AI proposes steps; you approve the ones you want, and Python runs them locally before checking the data again.
4. Prepare: dates, text and categories are converted into values suited to the selected algorithm, with scaling where needed.
5. Review results: compare data quality before and after, view charts and an algorithm shortlist, and export the cleaned CSV, model-ready CSV, replayable pipeline (`prepare_pipeline.pkl`), change log and HTML report.

The AI does not receive your dataset. It receives column names, types and statistics (sample values only if you opt in). It can choose only from a fixed list of operations and cannot run code.

Try it with `sample_data/sample_house_prices.csv` (Regression, target `price`).

Run tests with:

```bash
python tests/test_engine.py
```
