# Data

Audio files are **not** committed to Git (they are too large). Each team member
downloads the dataset locally and places it like this:

```
data/raw/
├── street/   # City centre / street
├── forest/   # Forest / nature
├── office/   # Office
├── home/     # Home
└── metro/    # Metro station
```

Folder names must match the keys of `CLASSES` in `src/soundscape/config.py`.

## Dataset

<!-- Person 1: fill in once the dataset is chosen -->
- **Source:** _TBD_ (candidates: TAU Urban Acoustic Scenes / DCASE, ESC-50, Freesound)
- **Licence:** _TBD_
- **Download:** _TBD_
- **Label mapping:** _which original labels map to which of our 5 classes_

`data/processed/` is for cached features (e.g. `.npy` files) produced by the pipeline.
