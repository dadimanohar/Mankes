import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()   # required for the packaged .exe (scikit-learn uses worker processes)
    from app.ui.app import run
    run()
