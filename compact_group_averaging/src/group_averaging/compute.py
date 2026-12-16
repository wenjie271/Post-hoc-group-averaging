"""Step 1 of 2: all rollouts and the numbers of the paper (needs the datasets and a GPU).

    python compute.py      # then: python production.py

errors.py: result files and snapshot fields in config.out_dir (resumable; complete files are skipped).
errors_statistics.py: config.statistics_file from the result files.
"""

import errors
import errors_statistics

if __name__ == "__main__":
    errors.main()
    errors_statistics.main()
