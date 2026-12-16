"""Step 0: download the test split of the datasets in args.py to config.well_base_path (uses curl).

    python the_well_download.py
"""

from pathlib import Path

from the_well.utils.download import well_download

import args
import config as cfg

if __name__ == "__main__":
    base_path = str(Path(cfg.well_base_path).parent)  # well_download writes to <base_path>/datasets/<dataset>
    for dataset in args.tables:
        print(dataset)
        well_download(base_path=base_path, dataset=dataset, split=cfg.split)
    print("done")
