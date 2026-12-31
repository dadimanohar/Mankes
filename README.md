# ManKes

ManKes is a Windows desktop app that cleans a dataset, converts it for the algorithm you choose, scores data quality before and after, and suggests suitable algorithms. Bring your own AI key (any OpenAI-compatible API or Anthropic).

## Download for Windows

**Latest published GitHub release: v1.0.1**

- **[Download ManKes v1.0.1 for Windows](https://github.com/dadimanohar/Mankes/releases/latest/download/ManKes-1.0.1-Setup.exe)**

### Previous version

- **[Download ManKes v1.0.0 for Windows](https://github.com/dadimanohar/Mankes/releases/download/v1.0.1/ManKes-Setup.exe)**


No separate Python installation is required. The installer is a Windows executable and includes the application and its dependencies.

1. Download `ManKes-1.0.1-Setup.exe`.
2. Run the installer. If Windows displays a security prompt, verify that the file was downloaded from this repository before continuing.
3. Follow the setup instructions.
4. Open **ManKes** from the Start menu or desktop shortcut.

SHA-256: `93da2cb666f4a86a69b400ced53763daa917d4e8e0e29d6d7a795d74ccff0de6`


## Contributors

- [Dadi Manohar Naidu](https://github.com/dadimanohar)
- [Keshava Harshith](https://github.com/Keshava-369)

See [CONTRIBUTORS.md](CONTRIBUTORS.md).

## Build the Windows application from source

Double-click `build.bat` on Windows (Python 3.11+ is required for building). The build outputs are:

- `dist\ManKes\ManKes.exe`
- `dist\ManKes-windows.zip`
- `dist\ManKes-Setup.exe` (when Inno Setup 6 is installed)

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
