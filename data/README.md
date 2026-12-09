# Course images

The 19,434 image files are the seven scene classes from the course Dropbox, including **desert**. `shards/` stores the original image bytes in ordinary ZIP files smaller than 18 MiB each. `shards.csv` records their counts and SHA-256 checksums. Each image has its original filename under `seg_train/<class>/` or `seg_test/<class>/`; the repeated outer Dropbox folder name was removed.

The notebook and command-line experiment extract these files automatically. The unmodified test set has 3,400 images. The complete split and any training exclusions are in `../results/manifest.csv`.
