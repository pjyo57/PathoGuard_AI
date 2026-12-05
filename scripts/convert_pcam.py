from pathlib import Path
from io import BytesIO

import h5py
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data" / "pcam_hf" / "data"
DEST = ROOT / "data" / "pcam"

DEST.mkdir(parents=True, exist_ok=True)

for split in ["valid", "test"]:

    files = sorted(SOURCE.glob(f"{split}-*.parquet"))

    if not files:
        raise FileNotFoundError(f"No files for {split}")

    total = sum(
        pq.ParquetFile(f).metadata.num_rows
        for f in files
    )

    assert total == 32768, (split, total)

    prefix = f"camelyonpatch_level_2_split_{split}"

    x_path = DEST / f"{prefix}_x.h5"
    y_path = DEST / f"{prefix}_y.h5"

    print(f"\nConverting {split}: {total} images")

    with h5py.File(x_path, "w") as fx, \
         h5py.File(y_path, "w") as fy:

        x = fx.create_dataset(
            "x",
            shape=(total, 96, 96, 3),
            dtype=np.uint8,
            chunks=(128, 96, 96, 3),
            compression="lzf"
        )

        y = fy.create_dataset(
            "y",
            shape=(total, 1, 1, 1),
            dtype=np.uint8
        )

        offset = 0

        for path in files:

            print("Reading:", path.name)

            parquet = pq.ParquetFile(path)

            for batch in parquet.iter_batches(
                batch_size=256,
                columns=["image", "label"]
            ):

                rows = batch.to_pylist()

                images = []
                labels = []

                for row in rows:

                    image = Image.open(
                        BytesIO(row["image"]["bytes"])
                    ).convert("RGB")

                    array = np.asarray(
                        image,
                        dtype=np.uint8
                    )

                    assert array.shape == (96, 96, 3)

                    images.append(array)
                    labels.append(int(row["label"]))

                end = offset + len(rows)

                x[offset:end] = np.stack(images)

                y[offset:end] = np.asarray(
                    labels,
                    dtype=np.uint8
                ).reshape(-1, 1, 1, 1)

                offset = end

                if offset % 4096 == 0:
                    print(f"Processed {offset}/{total}")

        assert offset == total

        labels = y[:].reshape(-1)

        print("Image shape:", x.shape)
        print("Label shape:", y.shape)
        print("Class counts:", np.bincount(labels))
        print("Conversion: PASS")

print("\nAll conversions completed.")
