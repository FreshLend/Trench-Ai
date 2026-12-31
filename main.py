import multiprocessing
from trench.cli import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()