# ManKes

ManKes is a Windows desktop app that cleans a dataset, converts it for the algorithm you choose, scores data quality before and after, and suggests suitable algorithms. Bring your own AI key (any OpenAI-compatible API or Anthropic).

## Download for Windows

**Latest published GitHub release: v1.0.1**

- **[Download ManKes v1.0.1 for Windows](https://github.com/dadimanohar/Mankes/releases/latest/download/ManKes-1.0.1-Setup.exe)**

### Previous version

- **[Download ManKes v1.0.0 for Windows](https://github.com/dadimanohar/Mankes/releases/download/v1.0.1/ManKes-Setup.exe)**

# ManKes 1.0.1

**Data in. Train-ready out.** ManKes cleans and preprocesses a dataset so that in machine learning you only
load it, split it and fit a model. It runs on your own computer, on Windows, macOS and Linux.

## Watch how to use it

[![Watch: how to use ManKes](docs/video-cover.png)](docs/mankes-how-to-use.mp4)

*2½ minutes, captions only, no sound.*

## Features

- **8 guided steps** with every change shown before you apply it, or **Autopilot** to run the middle steps in one click
- **Cleaning:** duplicates, ID and constant columns, data leakage, wrong types, outliers, missing values
- **Preprocessing:** text, dates and categories become numbers
- **Recheck and charts:** independent checks, a real training run, before and after views
- **Algorithm suggestion** and export of clean data, train/test files and ready Python code
- **Images, audio and video** cleaning, a **file converter** and **87 more algorithms**
- **Optional AI** with your own key (up to three saved connections)
- Light and dark mode

![Visualise step](docs/visualise.png)

| Suggest and export | Dark mode |
|---|---|
| ![Suggest and export](docs/suggest.png) | ![Dark mode](docs/dark-mode.png) |

## Get started

### Windows installer
If the [Releases](../../releases) page has a ManKes installer, download and run it.

### Run from source (Python 3.10 to 3.12)
```bash
pip install -r requirements.txt
python main.py
```
For all algorithms, also run:
```bash
pip install -r requirements-torch.txt -r requirements-algorithms.txt
```

### Build the app
Each system must be built on that system. The result is in `dist/ManKes`; keep the whole folder together.

| System | All algorithms | Smallest | GPU |
|---|---|---|---|
| Windows | `build.bat` | `build.bat lite` | `build.bat cuda <url>` (NVIDIA) or `build.bat directml` (AMD, Intel) |
| macOS | `./build.sh` | `./build.sh lite` | Apple GPU support included |
| Linux | `./build.sh` | `./build.sh lite` | `./build.sh gpu <url>` (NVIDIA or ROCm) |

`<url>` is the PyTorch index URL from [pytorch.org](https://pytorch.org) for your driver.
In the smallest build, algorithms that need the large libraries show "needs install".

## How to use

| Step | What you do |
|---|---|
| 1. Data | Drop in your file |
| 2. Algorithm | Pick the task and the column to predict |
| 3. Filter | Review and remove bad rows and columns |
| 4. AI repair | Fix outliers and fill missing values |
| 5. Preprocess | Turn everything into numbers |
| 6. Recheck | Confirm the data is ready |
| 7. Visualise | Compare before and after |
| 8. Suggest & export | Choose an algorithm and save your files |

Every stage is saved in `Documents/ManKes/<dataset>-<time>/`.

**Reads:** CSV, TSV, TXT, Excel, ODS, JSON, JSON Lines, XML, SQLite, Parquet, Feather, GZ, ZIP

**You get:**
- `cleaned_data`, `train`, `test` and `rows_to_check` as CSV, TSV, Excel or JSON
- `train.py` / `train.ipynb` to load, fit and score
- `recipe.pkl`, `change_log.json`, `quality_report.html`

Optionally, combine 2 to 5 algorithms into one model (stacking or voting). The app tests it and tells you
whether it beat the best single model.

## Images, audio and video

Add a folder, files or a ZIP. Folder names become class labels, and your originals are not changed.

- **Images:** removes broken, blank, tiny and copied files, then resizes
- **Audio:** removes silent, short, broken and copied files, then matches format and volume
- **Video:** removes broken, black, short and copied clips, then matches frames and size

## Privacy

The app uses a private server on `127.0.0.1`. Nothing is sent anywhere unless you connect an AI. Then
column statistics go to the provider you choose, and sample values only if you turn that on. The AI picks from
a fixed list of operations and cannot run code. Without a key, built-in rules are used.
Saved API keys are stored as plain text, and only if you ask.

## Limits

- **A quality score of 100 does not mean 100% accurate.** It means the listed checks passed.
- PDF, 3-D, medical scans (DICOM) and other special formats are not read.
- A supported GPU is used automatically, but the GPU paths have not been tried on real hardware.
- In testing, 56 of the 87 algorithms passed and 31 were not tested because their libraries were not installed.
- Audio and video were tested on generated files only.

## Tests

```bash
python tests/test_engine.py
python tests/test_v3.py
python tests/test_algorithms.py
python tests/test_device.py
python tests/test_cancel.py
python tests/test_real_data.py   # needs scikit-image
python tests/test_ui.py          # needs Playwright and FFmpeg
python tests/test_ui_cancel.py   # needs Playwright
```

## Developers

| | Links |
|---|---|
| **Dadi Manohar Naidu** | [GitHub](https://github.com/dadimanohar) · [LinkedIn](https://www.linkedin.com/in/dadi-manohar-naidu-476772359/) |
| **Keshava Harshith Manikyala** | [GitHub](https://github.com/Keshava-369) · [LinkedIn](https://www.linkedin.com/in/keshava-harshith-manikyala/) · [Portfolio](https://keshava-dev.xyz) |

## Licence

Free and open source under the [MIT Licence](LICENSE), ©
