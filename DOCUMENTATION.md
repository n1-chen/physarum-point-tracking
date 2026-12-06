# Skeleton Tracking: Code Documentation

This document describes two Python modules for analysing time-lapse images of a *Physarum* tube network:

- **`skeleton_tracking.py`**: image processing, sequences of skeletons (`SkelSeq`), point tracking between frames, measurements, and time-series analysis.
- **`gpt_visualizations.py`**: interactive and static viewers for `SkelSeq` data.

The notebook `skeletonization_demo.ipynb` shows the typical workflow from start to finish.

## Contents

1. [Overview](#1-overview)
   - [Requirements](#requirements)
   - [Importing](#importing)
   - [Conventions](#conventions)
   - [Typical workflow](#typical-workflow)
   - [Data stored on a SkelSeq](#data-stored-on-a-skelseq)
2. [skeleton_tracking.py](#2-skeleton_trackingpy)
   - [Saving and loading](#21-saving-and-loading)
   - [The SkelSeq class](#22-the-skelseq-class)
   - [Image processing](#23-image-processing)
   - [Heatmaps and frequency analysis](#24-heatmaps-and-frequency-analysis)
   - [Tube-element helpers](#25-tube-element-helpers)
   - [Viewer: visualize_synthetic_pixels](#26-viewer-visualize_synthetic_pixels)
   - [Lower-level correspondence functions](#27-lower-level-correspondence-functions)
   - [Internal functions](#28-internal-functions)
3. [gpt_visualizations.py](#3-gpt_visualizationspy)
4. [Known limitations](#4-known-limitations)

---

## 1. Overview

### Requirements

- Python ≥ 3.11
- scikit-image ≥ 0.26
- NumPy, SciPy, Matplotlib
- skan, tslearn, opencv-python
- ipympl and ipywidgets (interactive viewers)

### Importing

```python
%load_ext autoreload
%autoreload 2
%matplotlib widget

from skeleton_tracking import *
from gpt_visualizations import *
```

`skeleton_tracking.py` does not depend on `gpt_visualizations.py`. Importing `gpt_visualizations.py` requires `ipywidgets` and `IPython`.

### Conventions

| Topic | Convention |
|---|---|
| Coordinates | Points are `(row, column)` pixel coordinates, following Skan. Viewers convert these to Matplotlib's `(x, y)` when plotting. |
| Point labels | A point on a skeleton is identified by `(path_index, point_index)`: the Skan path number and the position along that path, starting at 0. |
| Frame indices | Frames are indexed `0 … n_skel - 1` in `skelsq.seq`. These are not image file numbers; frame 0 is the first file loaded. |
| Lost points | A point with no match in a later frame is marked `(-1, -1)`. Once lost, a point stays lost. |
| Mask values | `skel.mask` is an 8-bit image in which **0 is organism** and **255 is background**. |
| Units | Distances are in pixels and time is in frames. No physical calibration is applied. Where seconds are needed, they are set explicitly (for example `h` in `compute_frequency`). |
| Path direction | Skan does not keep a path's stored direction fixed between frames. The tracking code accounts for this; code that compares raw point indices between frames should not assume a fixed direction. |

### Typical workflow

```python
skelsq = SkelSeq()
skelsq.append_skel_by_num(
    list(range(1, 101)),                 # file numbers
    input_folder = "data/",
    file_prefix = "MP_canvas_",
    file_ext = ".tif",
    number_length = 5,
    timestamp_rows = None, timestamp_cols = None,
    opening_radius = 25, min_branch = 20,
)
skelsq.repair_flicker(tolerance = 8)                   # optional
skelsq.generate_skeleton_point_correspondences(force = True)
skelsq.generate_all_measurements(sigma = 1)

skelsq.trace_intensities()
skelsq.gaussian_smooth_intensities(sigma = 5)
skelsq.center_intensities()
skelsq.hilbert_intensities()
skelsq.detrend_intensities()
skelsq.hilbert_detrend_intensities()

save_skelseq(skelsq, "stored_skelsq/run_1_101.pkl")
```

Building skeletons and correspondences is the slow part of the workflow. Save the `SkelSeq` once it is built and reload it in later sessions with `load_skelseq`.

### Data stored on a SkelSeq

**On the `SkelSeq` object**

| Attribute | Contents | Created by |
|---|---|---|
| `seq` | List of Skan `Skeleton` objects, one per frame | constructor, `append_skel`, `append_skel_by_num` |
| `n_skel` | Number of frames | as above |
| `flicker_log` | List of dictionaries, one per patch | `repair_flicker` |
| `tracker_intensity`, `tracker_radial` | `{frame-0 point: list of values per frame}` | `trace_intensities` |
| `smooth_intensity`, `smooth_radial` | Gaussian-smoothed series (arrays) | `gaussian_smooth_intensities` |
| `centered_intensity`, `centered_radial` | Smoothed series minus their mean (lists) | `center_intensities` |
| `hilbert_intensity`, `hilbert_radial` | Analytic signals (complex arrays) | `hilbert_intensities` |
| `hilbert_intensity_amplitude`, `hilbert_radial_amplitude` | Hilbert amplitude (arrays) | `hilbert_intensities` |
| `hilbert_intensity_angle`, `hilbert_radial_angle` | Hilbert phase in radians, −π to π (arrays) | `hilbert_intensities` |
| `detrend_intensity`, `detrend_radial` | Centred series minus a moving-window mean (lists) | `detrend_intensities` |
| `hilbert_detrend_intensity`, `hilbert_detrend_intensity_amplitude`, `hilbert_detrend_intensity_angle`, and the `hilbert_detrend_radial…` equivalents | As the Hilbert attributes above, from detrended data | `hilbert_detrend_intensities` |
| `split_tracker`, `midpt_tracker` | Traces of tube-element split points and midpoints | `generate_tube_elements` |
| `metadata` | Free-form dictionary; set by the demo notebook, not used by the module | user |

All time-series dictionaries are keyed by **frame-0** point labels `(path, index)`. A series is shorter than the sequence when its point is lost before the last frame.

**On each frame (`skelsq.seq[k]`)**

| Attribute | Contents | Created by |
|---|---|---|
| `source_image` | Grayscale source image (after timestamp removal) | `processSkel` |
| `mask` | Organism mask (0 = organism, 255 = background) | `processSkel` |
| `point_correspondence` | `{(path, index): (path, index)}` into frame `k + 1`; `None` if not yet built; `-1` on the last frame | `generate_skeleton_point_correspondences` |
| `synthetic_pixels` | Set of `(row, col)` pixels added by flicker repair | `repair_flicker` |
| `intensity_map`, `radial_map` | `{(path, index): value}` | `generate_all_measurements` |
| `mass_map` | `{(path, index): list of (row, col) organism pixels}` | `generate_masses` |
| `splits`, `midpoints`, `tube_points`, `tube_points_inverse`, `tube_midpoints` | Tube-element definitions | `generate_tube_elements` |
| `mass_map_tube` | `{split point: list of (row, col) pixels}` | `aggregate_tube_masses` |

---

## 2. skeleton_tracking.py

### 2.1 Saving and loading

#### `save_skelseq(skelsq, filename)`

Saves a `SkelSeq`, or any picklable object, to `filename` with `pickle` (highest protocol).

| Parameter | Description |
|---|---|
| `skelsq` | Object to save, normally a `SkelSeq`. |
| `filename` | Destination path. The folder must already exist. |

**Returns:** `None`.

**Notes**

- Skan `Skeleton` objects hold a Numba graph wrapper (`nbgraph`) that cannot be pickled. On import, `skeleton_tracking.py` patches `Skeleton.__getstate__` and `Skeleton.__setstate__` so the wrapper is left out when saving and rebuilt when loading. The module must therefore be imported before saving or loading.
- Files are large: every frame stores its source image and mask.
- Files are tied to the versions of Skan, NumPy and the class definitions used to create them.

#### `load_skelseq(filename)`

Loads an object saved with `save_skelseq`.

| Parameter | Description |
|---|---|
| `filename` | Path of the pickle file. |

**Returns:** the stored object, normally a `SkelSeq`.

**Notes**

- Pickle records the module path of each class. Objects saved from code where `SkelSeq` was defined directly in a notebook refer to `__main__.SkelSeq`; these load when `SkelSeq` is available in the notebook namespace, for example after `from skeleton_tracking import *`.
- Loading a pickle can execute code. Only load files from trusted sources.
- Loaded objects use the class definitions that are current at load time, so methods added or changed since saving are available on the loaded object.

---

### 2.2 The SkelSeq class

`SkelSeq` stores an ordered sequence of Skan skeletons, one per frame, and provides tracking and analysis across them.

#### Building a sequence

##### `SkelSeq(seq=None)`

Creates a sequence.

| Parameter | Default | Description |
|---|---|---|
| `seq` | `None` | Optional list of Skan `Skeleton` objects. Each receives `point_correspondence = None`. The list is stored as given, not copied. |

##### `SkelSeq.append_skel(skel)`

Appends one skeleton as the new last frame.

| Parameter | Description |
|---|---|
| `skel` | A Skan `Skeleton`, normally from `processSkel`. Its `point_correspondence` is set to `None`. |

**Returns:** `None`.

**Notes**

- If the current last frame does not hold a correspondence dictionary (it holds `-1` or `None`), it is reset to `None`. The link from that frame to the new frame is then built by the next call to `generate_skeleton_point_correspondences` (or `trace_point`). Frames can therefore be appended after correspondences have been built.
- Results already computed from the shorter sequence (measurements, traces, Hilbert data) are not updated automatically.

##### `SkelSeq.append_skel_by_num(num, input_folder, file_prefix, file_ext, number_length, timestamp_rows=None, timestamp_cols=None, opening_radius=25, min_branch=20)`

Loads and skeletonizes image files by number and appends them in order. Each file is processed with `processSkel`.

| Parameter | Default | Description |
|---|---|---|
| `num` | – | A file number (int), a number string, or a **list** of either. |
| `input_folder` | – | Folder containing the images. |
| `file_prefix` | – | Text before the number in each file name, e.g. `"MP_canvas_"`. |
| `file_ext` | – | File extension including the dot, e.g. `".tif"`. |
| `number_length` | – | Number of digits in the zero-padded file number, e.g. `5` for `00001`. |
| `timestamp_rows`, `timestamp_cols` | `None` | Region blanked before processing; see `remove_timestamp`. |
| `opening_radius` | `25` | Radius (px) of the morphological opening that smooths the mask. |
| `min_branch` | `20` | Terminal branches shorter than this (px) are pruned. |

**Returns:** `None`.

**Notes**

- `num` must be a list to process several files; a `range` or NumPy array is not accepted (use `list(range(a, b))`).
- File names are built as `input_folder / (file_prefix + zero-padded number + file_ext)`. Integers are padded to `number_length` digits; strings are used as given.
- Each file number is printed as it is processed.

#### Repairing flicker

##### `SkelSeq.repair_flicker(tolerance=1, present_px=6, min_gap_px=12, tip_return_frac=0.5, snap_to_image=False, return_frac=0.85, anchor_px=None, max_detour=1.25, verbose=True)`

Fills in skeleton segments that disappear for a few frames and then return ("flicker"), so that point tracking is not interrupted at the gap.

*Status: experimental; marked as pending review in the source.*

**Run this immediately after building the skeletons**, before `generate_skeleton_point_correspondences` and `generate_all_measurements`. Each patched frame is rebuilt as a new Skeleton, which changes its path numbering.

| Parameter | Default | Description |
|---|---|---|
| `tolerance` | `1` | Maximum number of consecutive frames a segment may be missing and still be repaired. |
| `present_px` | `6` | A point counts as present in another frame if that frame's skeleton has a pixel within this distance (px). |
| `min_gap_px` | `12` | Gaps shorter than this arc length (px) are ignored. |
| `tip_return_frac` | `0.5` | A missing free end ("tip") counts as returned in a later frame if that frame covers at least this fraction of the missing stretch, continuously from its base. |
| `snap_to_image` | `False` | If true, each patch is routed along the darkest path in the source image, within `present_px` of the interpolated curve. |
| `return_frac` | `0.85` | Fraction of an interior or junction gap's points that must be present again in the later frame. |
| `anchor_px` | `None` | How far a junction in frame `k − 1` may be from frame `k`'s skeleton and still serve as an attachment point. Defaults to `3 * present_px`. |
| `max_detour` | `1.25` | An interior gap is skipped if frame `k` already connects its two ends by a route shorter than `max_detour` × the gap length (the tube was re-routed, not lost). |
| `verbose` | `True` | Also print patch types and the reasons other candidate gaps were skipped. |

**Returns:** `None`. Sets `skel.synthetic_pixels` on every frame and appends to `self.flicker_log`.

**Method**

Frames are processed in order; frame `k` is compared with the already-repaired frame `k − 1`. A stretch of a frame `k − 1` path with no frame-`k` skeleton within `present_px` is a candidate gap. It is repaired only if it reappears in a frame `k + t` with `t ≤ tolerance`. Gaps are classified as:

- **interior**: both ends still attach to frame `k`'s skeleton;
- **tip**: the gap includes a free end, whose position is interpolated between frames `k − 1` and `k + t`;
- **junction**: the gap includes a junction that also disappeared; all branches at it are patched to one shared, interpolated point.

The patch curve blends the frame `k − 1` and frame `k + t` curves (resampled by arc length, weight `1/(t + 1)`) and is shifted onto frame `k`'s attachment points. Small gaps between two nearby free ends are detected separately by topology.

**Notes**

- The first and last frames are never patched, because a gap can only be confirmed if a later frame exists.
- Only `mask` and `source_image` are carried over to rebuilt skeletons, and rebuilt skeletons are not pruned again. Existing correspondences, measurements and tube elements become stale; a warning is printed if they exist.
- In `generate_all_measurements`, synthetic pixels receive intensity 255 and radius 0.
- Each `flicker_log` entry contains `frame`, `kind`, `return_frame`, `ref_path` (path index in frame `k − 1`), `n_pixels`, `pixels`, `used_future`, and `snapped`.

#### Point correspondence and tracking

##### `SkelSeq.generate_skeleton_point_correspondences(force=False)`

Builds the point correspondence from each frame to the next and stores it as `skel.point_correspondence`.

| Parameter | Default | Description |
|---|---|---|
| `force` | `False` | If false, only frames whose correspondence is `None` are processed. If true, every frame is rebuilt. |

**Returns:** `None`. Each frame except the last holds a dictionary mapping every point `(path, index)` to a point in the next frame, or to `(-1, -1)` if it has no match. The last frame holds `-1`.

**Method** (per frame pair, in `correspond_all_points`)

1. The frame-to-frame shift is estimated from the centres of mass of the two skeleton images.
2. Paths are related by directed Hausdorff distance in both directions (`path_relation_mx`).
3. Related paths are grouped into one-to-one, one-to-many and many-to-one matches; paths with no relation are marked as vanished or new (`correspond_paths`).
4. For each group, multi-path sides are joined into one chain (`stitch_paths_skel`), the frame-to-frame shift is removed, the two sides are put in the same direction, and points are matched with a drift-corrected discrete Fréchet alignment (`frechet_pairs`).
5. Points without a match are marked `(-1, -1)`.

**Notes**

- This is the slowest step after skeletonization. Progress is printed per frame.
- Run `force=True` after any change to the skeletons (for example after `repair_flicker`) or to the matching code; stored correspondences are not updated otherwise.
- Every frame-`k` point is mapped to exactly one point (or lost). Several frame-`k` points can map to the same frame-`k + 1` point, and paths that are new in frame `k + 1` receive no incoming matches.
- If the Fréchet slope constraint cannot be satisfied for a pair of paths, the slope limit is raised by 2 and the match retried, with a printed message. A `RuntimeError` is raised if the limit reaches 1000.

##### `SkelSeq.trace_point(point, start=0)`

Follows one point through the sequence using the stored correspondences.

| Parameter | Default | Description |
|---|---|---|
| `point` | – | `(path, index)` label on frame `start`, as a tuple of ints. |
| `start` | `0` | Frame on which `point` is defined. |

**Returns:** a dictionary `{frame: (path, index)}` for frames `start` to `n_skel − 1`. Frames where the point has been lost hold `(-1, -1)`.

**Notes**

- Missing correspondences are built first (`generate_skeleton_point_correspondences(force=False)`), so the first call on a new sequence can take a long time.
- An invalid starting label is not reported: it is returned unchanged for frame `start` and is marked lost from the next frame onward.
- Correspondences link consecutive frames only, so small matching errors accumulate over long sequences (see [Known limitations](#4-known-limitations)).

#### Measurements

##### `SkelSeq.generate_all_measurements(sigma=4)`

Measures intensity and tube radius at every skeleton point of every frame.

| Parameter | Default | Description |
|---|---|---|
| `sigma` | `4` | Standard deviation (px) of the Gaussian blur applied to the source image before intensities are read. The demo notebook uses `1`. |

**Returns:** `None`. Sets `skel.intensity_map` and `skel.radial_map` on every frame, both `{(path, index): float}`.

**Method**

- **Intensity:** the source image is blurred only within the organism (a normalised, masked Gaussian filter), converted to integers, and read at each skeleton point. Background pixels are set to 255 before reading.
- **Radius:** the Euclidean distance (px) from each skeleton point to the nearest background pixel of the mask, from a distance transform.
- Synthetic pixels added by `repair_flicker` receive intensity 255 and radius 0.

**Notes:** run again after `repair_flicker` or any change to the skeletons.

##### `SkelSeq.trace_intensities()`

Builds intensity and radius time series for every frame-0 point.

**Returns:** `None`. Sets `self.tracker_intensity` and `self.tracker_radial`, dictionaries keyed by frame-0 `(path, index)`, each holding a list of values per frame.

**Notes**

- Requires `generate_all_measurements`. Builds missing correspondences through `trace_point`.
- Only points present in frame 0 are traced; paths that appear later are not included.
- A series stops at the frame where its point is lost, so series can be shorter than the sequence.
- `NaN` values within a series are filled by linear interpolation and trailing `NaN` values are removed. With the current measurement code, `NaN` values are not expected.

#### Time-series analysis

These methods form a chain. Each one computes the step before it **only if that step's results do not exist yet**; existing results are reused, even if they were made with different parameters. After changing a parameter, call each step again explicitly, in order, as in the [typical workflow](#typical-workflow).

##### `SkelSeq.gaussian_smooth_intensities(sigma=5)`

Smooths every intensity and radius series over time.

| Parameter | Default | Description |
|---|---|---|
| `sigma` | `5` | Standard deviation of the Gaussian, in frames (`scipy.ndimage.gaussian_filter1d`). |

**Returns:** `None`. Sets `self.smooth_intensity` and `self.smooth_radial`. Calls `trace_intensities` if `tracker_intensity` does not exist.

##### `SkelSeq.center_intensities()`

Subtracts each smoothed series' mean, in preparation for the Hilbert transform.

**Returns:** `None`. Sets `self.centered_intensity` and `self.centered_radial`. Calls `gaussian_smooth_intensities` if needed.

##### `SkelSeq.hilbert_intensities()`

Computes the analytic signal `x + iH(x)` of each centred series.

**Returns:** `None`. Sets, for both intensity and radius:

- `hilbert_intensity` / `hilbert_radial`: complex analytic signals;
- `hilbert_intensity_amplitude` / `hilbert_radial_amplitude`: amplitude (modulus);
- `hilbert_intensity_angle` / `hilbert_radial_angle`: phase in radians, wrapped to −π…π.

Calls `center_intensities` if needed.

##### `SkelSeq.detrend_intensities(window=30)`

Removes slow trends by subtracting a moving-window mean from each centred series.

| Parameter | Default | Description |
|---|---|---|
| `window` | `30` | Window length in frames. |

**Returns:** `None`. Sets `self.detrend_intensity` and `self.detrend_radial`.

**Notes**

- The window is centred on each frame where possible and shifted inward near the ends of the series, so every frame is compared with `window` frames of data (or the whole series, if it is shorter than `window`). See `frame_window`.
- A message is printed if `window` is at least the sequence length.
- Values near the start and end of each series are less reliable, particularly for runs that are short relative to `window`.
- Calls `center_intensities` if needed.

##### `SkelSeq.hilbert_detrend_intensities(window_size=30)`

As `hilbert_intensities`, but on the detrended series.

| Parameter | Default | Description |
|---|---|---|
| `window_size` | `30` | Passed to `detrend_intensities` **only if** detrended data does not exist yet; otherwise ignored. |

**Returns:** `None`. Sets `hilbert_detrend_intensity`, `hilbert_detrend_intensity_amplitude`, `hilbert_detrend_intensity_angle` and the corresponding `hilbert_detrend_radial…` attributes.

#### Pixel ownership and tube elements

##### `SkelSeq.generate_masses()`

Assigns every organism pixel of every frame to its nearest skeleton point.

**Returns:** `None`. Sets `skel.mass_map = {(path, index): [(row, col), …]}` on every frame.

**Notes:** this step is slow on large images; it loops over every organism pixel in Python and compares it with every skeleton point.

##### `SkelSeq.generate_tube_elements(length=10)`

Divides the frame-0 paths into tube elements of roughly equal length and follows them through the sequence.

*The source marks this method as deprecated in favour of a separate tube-network implementation that is not included in this version.*

| Parameter | Default | Description |
|---|---|---|
| `length` | `10` | Target element length (px). The demo notebook uses `20`. |

**Returns:** `None`. Sets:

- on `self`: `split_tracker` and `midpt_tracker`, traces (as from `trace_point`) of every split point and midpoint;
- on each frame: `splits` and `midpoints` (sorted traced labels; lost points appear as `(-1, -1)`), `tube_points` (`{split point: [points in the element]}`), `tube_points_inverse` (`{point: split point}`), and `tube_midpoints`.

**Notes**

- Elements are defined on frame 0 by `generate_all_splits`, and only their split points and midpoints are traced. In each later frame, the elements are rebuilt from the traced split points: an element is the run of points between two consecutive split points on the same path. Split points and midpoints are sorted separately in each frame, so the pairing of midpoints to elements can shift. Over long sequences, elements can become distorted, especially once points are lost.
- Builds missing correspondences through `trace_point`.

##### `SkelSeq.aggregate_tube_masses()`

Collects the pixels owned by each tube element.

**Returns:** `None`. Sets `skel.mass_map_tube = {split point: [(row, col), …]}` on every frame. The pixel count is an area in pixels, not a three-dimensional mass.

**Notes:** runs `generate_masses` and `generate_tube_elements` (default length) first if their results do not exist. *Marked as deprecated in the source, as for `generate_tube_elements`.*

##### `SkelSeq.generate_tube_network(tube_length)`

Not available in this version; raises `NotImplementedError`.

---

### 2.3 Image processing

#### `processSkel(num, input_folder="E:/diana data/", file_prefix="MP_canvas_", file_ext=".tif", number_length=5, timestamp_rows=None, timestamp_cols=None, opening_radius=25, min_branch=20)`

Loads one image and returns its skeleton. Normally called through `SkelSeq.append_skel_by_num`.

| Parameter | Default | Description |
|---|---|---|
| `num` | – | File number (int, zero-padded to `number_length`) or number string (used as given). |
| `input_folder`, `file_prefix`, `file_ext`, `number_length` | see signature | File-name settings; see `append_skel_by_num`. The default folder refers to the original data set and normally needs to be set. |
| `timestamp_rows`, `timestamp_cols` | `None` | Region to blank; see `remove_timestamp`. |
| `opening_radius` | `25` | Radius (px) of the morphological opening that smooths the mask outline. |
| `min_branch` | `20` | Terminal branches shorter than this (px) are pruned. |

**Returns:** a Skan `Skeleton` with two extra attributes: `source_image` (grayscale 8-bit image) and `mask` (0 = organism, 255 = background).

**Method**

1. Read the file with OpenCV and convert it to grayscale.
2. Blank the timestamp region, if given.
3. Segment the organism (`dark_otsu_merged_filter`): Otsu threshold, closing with a radius-5 disk, then keep only the dark region connected to the darkest pixel in the image (binary propagation with a radius-25 disk).
4. Erode the organism by dilating the background with a radius-10 disk.
5. Smooth the outline with a morphological opening of radius `opening_radius`.
6. Skeletonize, remove skeleton fragments of 25 pixels or fewer, build a Skan `Skeleton`, and prune short terminal branches (`prune_small_branches`).

**Notes**

- Raises `FileNotFoundError` if the file does not exist.
- The segmentation assumes 8-bit images of a **dark organism on a light background**, forming a **single connected region** that contains the darkest pixel. Disconnected pieces are discarded.
- The fixed sizes in steps 3–6 (5, 25, 10 and 25 px) were chosen for the original data's magnification and may need adjusting for other imaging set-ups.
- Skeletonization dominates the run time (about 30 s per frame for large images).
- The source image is stored on every skeleton, which makes sequences memory-intensive.

#### `thresholdFrame(img, method="isodata")`

Binarises a grayscale image with a scikit-image threshold.

| Parameter | Default | Description |
|---|---|---|
| `img` | – | 2D grayscale image, normally 8-bit. |
| `method` | `"isodata"` | One of `"isodata"`, `"otsu"` (global thresholds), `"sauvola"`, `"niblack"` (local thresholds, scikit-image defaults). |

**Returns:** an 8-bit image with 255 where `img` is above the threshold and 0 elsewhere.

**Raises:** `ValueError` for an unknown method.

#### `remove_timestamp(img, rows=None, cols=None)`

Sets a rectangular region of an image to 255 (white), to remove a burned-in timestamp.

| Parameter | Default | Description |
|---|---|---|
| `img` | – | Image array. **Modified in place.** |
| `rows`, `cols` | `None` | `(start, stop)` row and column ranges. Either value may be `"max"` for the image edge. If either `rows` or `cols` is `None`, the image is returned unchanged. |

**Returns:** the image.

#### `prune_small_branches(skeleton, threshold)`

Removes short terminal branches (junction-to-endpoint) from a Skan skeleton, repeating until none remain, since pruning one branch can turn another into a terminal branch.

| Parameter | Description |
|---|---|
| `skeleton` | A Skan `Skeleton`. |
| `threshold` | Branches with a length below this (in the skeleton's spacing units; pixels by default) are removed. |

**Returns:** the pruned `Skeleton` (a new object).

**Notes:** isolated paths with two free ends are not pruned. The function also computes the skeleton's path lengths (`skel.distances`), which `path_relation_mx` relies on.

---

### 2.4 Heatmaps and frequency analysis

#### `measurement_heatmap(skelsq, measurement="radial", data_dict=None)`

Arranges per-point time series into a 2D array for plotting.

| Parameter | Default | Description |
|---|---|---|
| `skelsq` | – | A `SkelSeq`. |
| `measurement` | `"radial"` | `"radial"` or `"intensity"`; selects `tracker_radial` or `tracker_intensity` when `data_dict` is not given. |
| `data_dict` | `None` | Any dictionary keyed by frame-0 `(path, index)` with one series (list or array) per point, e.g. `skelsq.detrend_radial`. |

**Returns:** a `(points, n_skel)` float array. Rows are frame-0 points in path order (path 0 from index 0, then path 1, …); columns are frames. Series that end early are padded with `NaN`.

**Notes:** the input dictionary is not modified. Raises `ValueError` for an unknown `measurement` when `data_dict` is not given.

#### `frequency_heatmap(skelsq, measurement="radial", window=40, h=3)`

Computes the instantaneous oscillation frequency of every frame-0 point from its detrended Hilbert phase.

| Parameter | Default | Description |
|---|---|---|
| `skelsq` | – | A `SkelSeq` on which `hilbert_detrend_intensities` has been run. |
| `measurement` | `"radial"` | `"radial"` or `"intensity"`. |
| `window` | `40` | Moving-average window, in frames, for the smoothed frequency. |
| `h` | `3` | Time between frames, in seconds. Frequencies are in Hz when `h` is in seconds. |

**Returns:** `(freq_map, freq_map_avg)`, two `(points, n_skel)` float arrays with the same row order as `measurement_heatmap`: the instantaneous frequency, and its moving average.

**Notes**

- The moving average is taken over each point's own series before padding, so frames near the end of a shortened series are not averaged with padding.
- Rows for points with fewer than two frames of data are `NaN`.
- Values near the ends of each series are affected by the detrending and Hilbert transform (edge effects).

#### `compute_frequency(arr, h=3)`

Instantaneous frequency from a phase series.

| Parameter | Default | Description |
|---|---|---|
| `arr` | – | Phase in radians (wrapped values are unwrapped). At least two values. |
| `h` | `3` | Time between samples (seconds per frame). |

**Returns:** a list of frequencies (cycles per unit of `h`): the derivative of the unwrapped phase divided by 2π, using central differences inside the series and one-sided differences at its ends.

#### `moving_avg_data(data, window=30)`

Moving average of a 1D series.

| Parameter | Default | Description |
|---|---|---|
| `data` | – | Sequence of numbers. |
| `window` | `30` | Window length in frames. |

**Returns:** a list of the same length. Windows follow `frame_window`.

#### `frame_window(i, size, seq_length)`

Window used by `detrend_intensities` and `moving_avg_data`.

| Parameter | Description |
|---|---|
| `i` | Index of the current frame. |
| `size` | Requested window length. |
| `seq_length` | Length of the series. |

**Returns:** `(start, stop)` for slicing (`series[start:stop]`). The window has `min(size, seq_length)` frames, is centred on `i` where possible, and is shifted inward near the ends of the series.

---

### 2.5 Tube-element helpers

#### `generate_all_splits(skel, tube_length)`

Divides every path of a skeleton into elements of roughly equal length.

| Parameter | Description |
|---|---|
| `skel` | A Skan `Skeleton`. |
| `tube_length` | Target element length (px). |

**Returns:** a tuple of four lists:

| Output | Contents |
|---|---|
| `splits` | `(path, index)` of the **last** point of each element. |
| `lengths` | One list of element lengths (px) per path (not labelled by path). |
| `midpoints` | `(path, index)` of the point closest to each element's midpoint. |
| `starts` | `(path, index)` of the first point of each element. |

**Notes**

- For each path, the number of elements is whichever of ⌊L / `tube_length`⌋ and ⌈L / `tube_length`⌉ gives an element length closest to `tube_length`, where L is the path length. Paths shorter than `tube_length` form a single element; for these, NumPy prints a divide-by-zero `RuntimeWarning`, which does not affect the result.
- `visualize_skelseq_tube_elements` expects a function that returns only the first three outputs. Pass `split_function = lambda skel, length: generate_all_splits(skel, length)[:3]`, as in the demo notebook.

#### `path_lengths(skel, path, end_index=None, start_index=0)`

Cumulative arc length along one path.

| Parameter | Default | Description |
|---|---|---|
| `skel` | – | A Skan `Skeleton`. |
| `path` | – | Path index. |
| `end_index` | `None` | Last point to include (inclusive); defaults to the end of the path. |
| `start_index` | `0` | First point; its distance is 0. |

**Returns:** a list of distances (px) from point `start_index`, one per point up to `end_index`.

---

### 2.6 Viewer: `visualize_synthetic_pixels`

#### `visualize_synthetic_pixels(skelseq, patched_only=False, figsize=(9, 8), markersize=4)`

Steps through a sequence showing each skeleton in grey and the pixels added by `repair_flicker` in red.

| Parameter | Default | Description |
|---|---|---|
| `skelseq` | – | A `SkelSeq`. |
| `patched_only` | `False` | If true, the slider steps only through frames that were patched. |
| `figsize` | `(9, 8)` | Figure size in inches. |
| `markersize` | `4` | Size of the synthetic-pixel markers. |

**Returns:** `(fig, ax, slider)`.

**Notes:** the title lists the number of synthetic pixels and the patch types for the frame. Toolbar zoom is kept when the frame changes. Raises `ValueError` if `patched_only=True` and no frame was patched. Requires an interactive backend (`%matplotlib widget`).

---

### 2.7 Lower-level correspondence functions

These functions are called by `generate_skeleton_point_correspondences`. They can also be used directly to inspect or diagnose matching between two frames.

#### `correspond_all_points(skel1, skel2)`

Builds the point correspondence from `skel1` to `skel2` (see the method under `generate_skeleton_point_correspondences`).

**Returns:** `{(path, index): (path, index)}` covering every point of `skel1`, with `(-1, -1)` for unmatched points.

**Notes:** useful with `visualize_frechet_pairing_simple(skel1, skel2, correspondence=correspond_all_points(skel1, skel2))` to view a freshly computed match instead of the stored one.

#### `path_relation_mx(skel1, skel2, center_dist=-1, hdarr="")`

Relates each path of `skel1` to at most one path of `skel2`.

| Parameter | Default | Description |
|---|---|---|
| `skel1`, `skel2` | – | Skan skeletons. |
| `center_dist` | `-1` | Distance (px) between the two skeletons' centres of mass. Computed if `-1`. |
| `hdarr` | `""` | Reserved for a precomputed distance matrix. Leave at the default: passing an array is not currently supported. |

**Returns:** an `(n_paths1, n_paths2)` array of 0/1. Path `i` is related to its nearest `skel2` path `j` (by directed Hausdorff distance from `i` to `j`) if that distance is at most `0.25 × center_dist + 75` px and at most `0.25 × center_dist` plus half the shorter path's length.

**Notes**

- The relation is not symmetric; `correspond_all_points` uses both `path_relation_mx(skel1, skel2)` and `path_relation_mx(skel2, skel1)`. The pair can be inspected with `browse_path_relations`.
- Requires `skel.distances` to be populated (done by `prune_small_branches` in `processSkel`, and by `repair_flicker` for rebuilt frames).
- The 75 px threshold is an absolute pixel value.

#### `correspond_paths(pr1, pr2)`

Groups related paths into matches.

| Parameter | Description |
|---|---|
| `pr1` | `path_relation_mx(skel1, skel2)`. |
| `pr2` | `path_relation_mx(skel2, skel1)`. |

**Returns:** a list of pairings: `(p1, p2)` one-to-one; `(p1, [q1, q2, …])` one path splitting into several; `([p1, p2, …], q)` several paths merging into one; `(p1, -1)` a path that vanishes; `(-1, q)` a path that is new in `skel2`.

#### `correspondence_func(skel1, skel2, group1, group2, max_slope=8.0, shift=None)`

Matches the points of one pairing from `correspond_paths`.

| Parameter | Default | Description |
|---|---|---|
| `skel1`, `skel2` | – | Skan skeletons. |
| `group1`, `group2` | – | Path index or list of path indices on each side. At most one side may be a list. |
| `max_slope` | `8.0` | Initial Itakura slope limit for the Fréchet alignment; raised by 2 on each infeasible attempt, with a `RuntimeError` at 1000. |
| `shift` | `None` | `(row, col)` frame-to-frame shift, subtracted from `skel2`'s coordinates before matching. |

**Returns:** `(paths, pairing, abspath)`:

- `paths`: per-path lists of `(i, j)` index pairs;
- `pairing`: the path pairs covered;
- `abspath`: list of `([path1, i], [path2, j])` point matches, the form used to build `point_correspondence`.

**Notes:** multi-path sides are joined with `stitch_paths_skel`; paths that do not attach to the chain are left unmatched, with a printed message. Raises `RuntimeError` if both groups contain several paths.

#### `frechet_pairs(path1, path2, max_slope=8.0, step=1.0)`

Point matching between two paths with reduced systematic drift. Used by `correspondence_func`.

*Status: experimental; marked as pending review in the source.*

| Parameter | Default | Description |
|---|---|---|
| `path1`, `path2` | – | `(n, 2)` arrays of `(row, col)`, already in the same direction and with any frame-to-frame shift removed. |
| `max_slope` | `8.0` | Itakura slope limit passed to `tslearn.metrics.frechet_path`. |
| `step` | `1.0` | Resampling spacing (px). |

**Returns:** a list of `(i, j)` pixel-index pairs, one for every point `i` of `path1`, in the same form as `frechet_path(...)[0]`.

**Method:** a discrete Fréchet alignment constrains only its worst-matched pair, so many alignments are equally optimal, and tslearn always resolves these ties in the same direction. Over many frames this makes tracked points slide along tubes. `frechet_pairs` reduces the effect by (1) matching copies of both paths resampled at even arc-length spacing, since skeleton pixels are 1 px apart on straight steps and 1.41 px apart on diagonal ones, and (2) matching both forwards and with both paths reversed, then averaging where each point lands along `path2`, so the tie-breaking biases cancel.

**Notes:** if the slope constraint is infeasible, `frechet_path`'s `RuntimeWarning` is passed through unchanged, so the retry logic in `correspondence_func` still applies. Each call runs two Fréchet alignments.

#### `stitch_paths(paths, indices=None)` and `stitch_paths_skel(skel, indices)`

Join several paths into one chain. `stitch_paths_skel` reads the paths from a skeleton and calls `stitch_paths`.

**Returns:** `(chain, order, orientation)`: the concatenated `(row, col)` chain; the path indices in chain order; and, for each, `True` if the path keeps its stored direction or `False` if it is reversed.

**Notes:** the chain is grown from the first path by repeatedly attaching the remaining path with the smallest endpoint gap. Paths whose nearest gap exceeds 100 px are left out, with a printed message. The overall direction of the chain is arbitrary.

#### `same_direction(path_a, path_b, n_samples=50)`

**Returns:** `True` if `path_b` runs in the same direction as `path_a`. Both paths are resampled to `n_samples` points by arc length and compared point-by-point forwards and backwards; the closer pairing wins.

---

### 2.8 Internal functions

These functions support the public interface and are not normally called directly.

| Function | Purpose |
|---|---|
| `_skeleton_getstate`, `_skeleton_setstate` | Pickling support for Skan skeletons (see `save_skelseq`). |
| `dark_otsu_merged_filter(img, dilation_radius=20)` | Segmentation step of `processSkel`. |
| `dark_filter(img)` | Marks an 11 × 11 square around the darkest pixel; the seed for `dark_otsu_merged_filter`. |
| `path_distance(path1, path2)` | Directed Hausdorff distance (SciPy). |
| `hd_dist_arr(skel1, skel2)` | Directed Hausdorff distances between all path pairs, in both directions. |
| `generate_intensity_radial_maps(skel, sigma)` | Per-frame measurement step of `generate_all_measurements`. |
| `adj_gaussian_filter(img, mask, sigma=5)`, `adj_gaussian_filter_skel(skel, sigma=5)` | Gaussian blur restricted to the organism. |
| `generate_pt_assoc(skel)` | Per-frame step of `generate_masses`. |
| `interpolate_nan(arr)` | Fills `NaN` gaps by interpolation; used by `trace_intensities`. |
| `split_path_into_tubes(skel, path, tube_length)` | Per-path step of `generate_all_splits`. |
| `tube_element_parser(splits, midpoints)` | Builds the element dictionaries for `generate_tube_elements`. |
| `_arc_length`, `_resample_path`, `_frechet_targets`, `_nearest_index` | Helpers for `frechet_pairs`. |
| `SkelSeq._update_nskel()` | Keeps `n_skel` in step with `seq`. |

---

## 3. gpt_visualizations.py

### General notes

- **Backend.** The interactive viewers need `%matplotlib widget` (ipympl). Switching a notebook to `%matplotlib inline` stops widget figures responding until the widget backend is selected again.
- **Keep the returned objects.** Assign each viewer's return value (e.g. `fig, ax, slider = …`). Matplotlib widgets stop responding if nothing refers to them; most viewers also store their controls on the figure as a safeguard.
- **Coordinates.** Viewers read `(row, col)` coordinates and plot them as `(x, y)`, with row 0 at the top.
- **Tracking.** Viewers that follow points use `skelseq.trace_point` or the stored `point_correspondence` dictionaries, and build missing correspondences first.
- **Source images.** Where offered, the source-image background is contrast-scaled per frame unless limits are given.

### `visualize_skelseq_points(skelseq, points, show_image=False, figsize=(10, 8), markersize=8)`

Shows several tracked points moving through the sequence.

| Parameter | Default | Description |
|---|---|---|
| `skelseq` | – | A `SkelSeq`. |
| `points` | – | Iterable of frame-0 `(path, index)` labels. |
| `show_image` | `False` | Initial state of the "Source image" checkbox. |
| `figsize` | `(10, 8)` | Figure size in inches. |
| `markersize` | `8` | Marker diameter, in points. |

**Returns:** `(fig, ax, slider, image_checkbox)`.

**Notes**

- Each point is traced once with `skelseq.trace_point` and keeps one colour throughout. Lost points are hidden; the title reports how many points are visible.
- Raises `ValueError` if a traced label falls outside the skeleton of its frame.
- Point labels refer to frame 0 and depend on the data set; check that the path has enough points (e.g. with `len(skelsq.seq[0].path_coordinates(p))`).

### `visualize_skelseq_intensity(skelseq, initial_measurement="intensity", …, track_point=None, track_start=0, track_color="white", track_size=None)`

Frame-by-frame view of the intensity and radius measured along the skeleton, with optional tracking of a single point.

| Parameter | Default | Description |
|---|---|---|
| `skelseq` | – | A `SkelSeq` with `intensity_map` and `radial_map` on every frame. |
| `initial_measurement` | `"intensity"` | `"intensity"` or `"radial"`. |
| `figsize` | `(10, 8)` | Figure size in inches. |
| `linewidth` | `2` | Width of the coloured skeleton lines. |
| `intensity_cmap` | `None` | Colormap for intensity; `None` selects a purple–blue–yellow–red map. |
| `radial_cmap` | `"viridis"` | Colormap for radius. |
| `intensity_limits`, `radial_limits` | `None` | `(min, max)` colour limits. By default, each is the data range over the whole sequence. |
| `radial_emphasis` | `False` | Initial state of the fixed radius palette (purple at 0, yellow at `radial_emphasis_yellow`, red at `radial_emphasis_red` and above), which highlights changes in thin tubes. |
| `radial_emphasis_yellow`, `radial_emphasis_red` | `10`, `20` | Radius values (px) for the emphasis palette. |
| `show_source_image` | `False` | Initial state of the source-image checkbox. |
| `source_cmap`, `source_alpha`, `source_limits` | `"gray"`, `0.65`, `None` | Colormap, opacity and optional fixed limits for the source image. |
| `frames_per_second` | `5` | Playback rate. |
| `loop` | `False` | Restart playback after the last frame. |
| `autoplay` | `False` | Start playback when the viewer opens. |
| `cache_size` | `8` | Number of prepared frames kept in memory. |
| `track_point` | `None` | Optional `(path, index)` label on frame `track_start` to follow. |
| `track_start` | `0` | Frame on which `track_point` is defined. |
| `track_color` | `"white"` | Colour of the tracking ring (drawn over a black halo). |
| `track_size` | `None` | Ring diameter in points; chosen automatically if `None`. |

**Returns:** `(fig, ax, frame_slider, display_options, play_button)`. `display_options` holds the "Radial", "Radius emphasis" and "Source image" checkboxes.

**Notes**

- Each line segment is coloured by the average of its two endpoint values; missing or non-finite values are transparent.
- Intensity and radius keep separate colour scales. Zooming a colorbar changes the displayed range for that measurement until the viewer is closed.
- With `track_point`, the point is traced once and marked by a ring drawn beneath the skeleton. A second title line reports the point's current label and value, or the frame from which it has been lost. The traced labels are stored on `fig._skelseq_intensity_track`.

### `visualize_skelseq_hilbert(skelseq, initial_measurement="intensity", initial_component="amplitude", …, detrended=True)`

Frame-by-frame view of the Hilbert amplitude or phase of every tracked point.

| Parameter | Default | Description |
|---|---|---|
| `skelseq` | – | A `SkelSeq` with Hilbert results (see `detrended`). |
| `initial_measurement` | `"intensity"` | `"intensity"` or `"radial"`. |
| `initial_component` | `"amplitude"` | `"amplitude"` or `"angle"`. |
| `figsize`, `linewidth` | `(10, 8)`, `2` | Figure size and line width. |
| `intensity_amplitude_cmap` | `None` | Colormap for intensity amplitude; `None` selects a purple–blue–yellow–red map. |
| `radial_amplitude_cmap` | `"viridis"` | Colormap for radius amplitude. |
| `angle_cmap` | `"twilight"` | Cyclic colormap for phase. |
| `intensity_amplitude_limits`, `radial_amplitude_limits` | `None` | `(min, max)` amplitude limits; by default the data range. |
| `angle_limits` | `(-π, π)` | Initial phase limits. |
| `show_source_image`, `source_cmap`, `source_alpha`, `source_limits` | as in `visualize_skelseq_intensity` | Source-image background. |
| `frames_per_second`, `loop`, `autoplay`, `cache_size` | as in `visualize_skelseq_intensity` | Playback and caching. |
| `detrended` | `True` | If true, shows the detrended results (`hilbert_detrend_*`, from `hilbert_detrend_intensities`). If false, shows the plain results (`hilbert_*`, from `hilbert_intensities`). |

**Returns:** `(fig, ax, frame_slider, display_options, play_button)`. `display_options` holds the "Radial", "Angle" and "Source image" checkboxes.

**Notes**

- Values belong to frame-0 points; each point is drawn where `trace_point` places it in each frame. Frames after a point is lost are transparent.
- If several frame-0 points are traced to the same point, their values are averaged. Phase values are averaged as angles (circular mean), as are the phases at the two ends of each line segment.
- An `AttributeError` naming the method to run is raised if the selected Hilbert results do not exist.
- The title and colorbar indicate whether detrended data is shown. Prepared data is stored on `fig._skelseq_hilbert_data`.

### `visualize_frechet_pairing_simple(skel1, skel2, path=0, correspondence=None, figsize=(13, 6.5), faint_alpha=0.35, pick_radius=15)`

Shows how the points of a selected path in one frame were matched to the next frame.

| Parameter | Default | Description |
|---|---|---|
| `skel1`, `skel2` | – | Consecutive frames, e.g. `skelsq.seq[k]` and `skelsq.seq[k + 1]`. |
| `path` | `0` | `skel1` path shown first. |
| `correspondence` | `None` | Optional `{(path, index): (path, index)}` dictionary from `skel1` to `skel2`. Defaults to `skel1.point_correspondence`; pass `correspond_all_points(skel1, skel2)` to view a freshly computed match. |
| `figsize` | `(13, 6.5)` | Figure size in inches. |
| `faint_alpha` | `0.35` | Opacity of the match lines in the close-up. |
| `pick_radius` | `15` | Maximum distance (screen pixels) between a click and a path. |

**Returns:** `(fig, (ax_net, ax_pair), (path_slider, pair_slider))`.

**Display**

- **Left panel:** the whole `skel1` skeleton. The selected path is blue; the `skel2` path(s) its points were matched to are dashed orange, in place; the current point pair is marked in red.
- **Right panel:** a close-up in which the matched `skel2` paths are shifted beside the selected path so that the match lines are visible. Roughly parallel lines indicate a consistent match; crossing lines indicate a reversed or scrambled match. Red crosses mark points with no match, white circles mark index 0 of each path (its stored direction), and labels name each path. The title reports the number of matched and lost points and the median distance moved.

**Controls**

- Select a path by clicking it in the left panel (with pan/zoom switched off), with the "Path" slider, or with the `[` and `]` keys.
- Step through matched points with the "Pair" slider or the `,` and `.` keys. Keys respond after the figure has been clicked once.

**Notes**

- The view shows the stored correspondence, i.e. what `trace_point` follows, regardless of the matching method used to create it.
- Raises `ValueError` if `skel1` has no correspondence (including when `skel1` is the last frame), or if matches refer to paths or points that do not exist in `skel2` (i.e. `skel2` is not the frame the correspondence was built against).

### `make_skelseq_kymograph(skelseq, path_indices=None, measurement="intensity")`

Builds a kymograph: one row per tracked point, one column per frame.

| Parameter | Default | Description |
|---|---|---|
| `skelseq` | – | A `SkelSeq` with measurements on every frame. |
| `path_indices` | `None` | Frame-0 path indices, or `None` for all paths. |
| `measurement` | `"intensity"` | `"intensity"` or `"radial"`. |

**Returns:** `(kymograph, info)`:

- `kymograph`: a `(surviving_points, frames)` float array.
- `info`: a dictionary with `measurement`, `layout`, `ordered_paths`, `orientations`, `starting_points`, `row_path_ids`, `path_spans` (row range of each path), `n_initial_points`, `n_surviving_points`, `n_removed_points`, `removed_points` (with the first missing frame and the reason), and `n_frames`.

**Row layout** (`info["layout"]`)

- `"line"`: the selected paths join end-to-end into one unbranched, open line. Rows follow the line, reversing paths where needed, and each shared endpoint appears once.
- `"paths"`: used for all paths (`path_indices=None`) and for selections that branch, have gaps or form loops. Paths are placed one after another in the order given, each from its first to its last point. Junction points shared by several paths appear once per path.

**Notes**

- A point is **removed** if it is lost in any frame, so only points tracked through the whole sequence appear. The number removed is printed.
- Missing measurement values do not remove a point; they appear as `NaN`.
- Points are followed through the stored correspondences, which are built first if missing.

### `plot_skelseq_kymograph(kymograph, info, figsize=(10, 6), cmap=None, limits=None, interpolation="nearest")`

Plots a kymograph from `make_skelseq_kymograph`.

| Parameter | Default | Description |
|---|---|---|
| `kymograph`, `info` | – | Outputs of `make_skelseq_kymograph`. |
| `figsize` | `(10, 6)` | Figure size in inches. |
| `cmap` | `None` | Colormap; defaults to `"magma"` for intensity and `"viridis"` for radius. |
| `limits` | `None` | `(min, max)` colour limits. |
| `interpolation` | `"nearest"` | Passed to `imshow`. |

**Returns:** `(figure, axis, image, colorbar)`.

**Notes:** white lines separate paths. Rows are labelled by path when there are at most 30 paths. Raises `ValueError` if the kymograph is empty or does not match `info`.

### `visualize_skelseq_tube_elements(skelseq, tube_length, normalize=False, initial_measurement="intensity", split_function=None, …)`

Frame-by-frame view of tube elements, each coloured by the measurement at its midpoint.

| Parameter | Default | Description |
|---|---|---|
| `skelseq` | – | A `SkelSeq` with measurements on every frame. |
| `tube_length` | – | Target element length (px), passed to `split_function`. |
| `normalize` | `False` | If true, each element's intensity and radius series are converted to z-scores (its own mean and standard deviation over time). Constant series are shown as 0. |
| `initial_measurement` | `"intensity"` | `"intensity"` or `"radial"`. |
| `split_function` | `None` | Function `(skeleton, tube_length) → (split_points, lengths, midpoints)`. Use `lambda skel, length: generate_all_splits(skel, length)[:3]`; see the notes. |
| `figsize`, `linewidth` | `(10, 8)`, `3` | Figure size and line width. |
| `intensity_cmap`, `radial_cmap` | `None`, `"viridis"` | Colormaps for raw values. |
| `normalized_cmap` | `"coolwarm"` | Diverging colormap used when `normalize=True`. |
| `intensity_limits`, `radial_limits` | `None` | `(min, max)` limits for raw values or z-scores. |
| `show_source_image`, `source_cmap`, `source_alpha`, `source_limits` | as in `visualize_skelseq_intensity` | Source-image background. |
| `frames_per_second`, `loop`, `autoplay`, `cache_size` | as in `visualize_skelseq_intensity` | Playback and caching. |

**Returns:** `(fig, ax, frame_slider, display_options, play_button)`. Element definitions, traces, values and statistics are stored on `fig._skelseq_tube_element_data`.

**Notes**

- Elements are defined on frame 0 by `split_function`. Every point of every element is then followed through the stored correspondences, and each element is coloured in each frame by the value at its traced midpoint.
- The viewer builds its own elements and does not use the results of `SkelSeq.generate_tube_elements`.
- `generate_all_splits` returns four values, while this viewer expects three, so the `[:3]` wrapper above is required. With `split_function=None`, the viewer looks for `generate_all_splits` in its own module and then in the notebook namespace. It raises a `NameError` if the function is not found, and a `ValueError` if it is found, because the function returns four values.
- Requires `%matplotlib widget`.

### `compare_skeleton_paths(skel1, skel2, paths1, paths2=None, mode="side-by-side", alpha=0.35, line_width=1, highlight_width=3)`

Static plot of two skeletons with selected paths highlighted; useful for checking path matches between frames.

| Parameter | Default | Description |
|---|---|---|
| `skel1`, `skel2` | – | Skan skeletons. |
| `paths1` | – | Path index or list of indices to highlight in `skel1`. |
| `paths2` | `None` | Path index or list for `skel2`; defaults to `paths1`. |
| `mode` | `"side-by-side"` | `"side-by-side"` (two panels) or `"overlay"` (one panel; `skel2` dashed). |
| `alpha` | `0.35` | Opacity of the other paths. |
| `line_width`, `highlight_width` | `1`, `3` | Line widths in points. |

**Returns:** `(fig, axes)`.

**Notes:** paths are paired by position (`paths1[0]` with `paths2[0]`, and so on) for colours and legend labels; the function does not compute any correspondence.

### `browse_path_relations(skel1, skel2, M1, M2, figsize=(10, 4.5), …)`

Interactive view of the path-level relations used by the tracker.

| Parameter | Default | Description |
|---|---|---|
| `skel1`, `skel2` | – | Skan skeletons (normally consecutive frames). |
| `M1` | – | `(n_paths1, n_paths2)` relation matrix, e.g. `path_relation_mx(skel1, skel2)`. |
| `M2` | – | `(n_paths2, n_paths1)` relation matrix, e.g. `path_relation_mx(skel2, skel1)`. |
| `figsize` | `(10, 4.5)` | Figure size in inches. |
| `base_color`, `source_color`, `outgoing_color`, `incoming_color`, `reciprocal_color` | grey, blue, orange, green, purple | Colours for unselected, selected and related paths. |
| `base_width`, `highlight_width` | `1`, `4` | Line widths in points. |

**Returns:** `(fig, axes, controls)`, where `controls` is the ipywidgets box with the skeleton selector, path slider and status text.

**Display:** the selected path is blue. Paths related in both directions are purple; paths related only from the selected path are orange; paths related only towards it are green. The status text lists each group.

**Notes:** raises `ValueError` if the matrix shapes do not match the skeletons. Requires ipywidgets.

### `visualize_skeleton_intensity(skel, measurement="intensity")`

Static plot of one skeleton coloured by intensity or radius.

| Parameter | Default | Description |
|---|---|---|
| `skel` | – | A Skan `Skeleton` with `intensity_map` and `radial_map`. |
| `measurement` | `"intensity"` | `"intensity"` or `"radial"`. |

**Returns:** `(fig, ax)`. Each segment is coloured by the average of its two endpoint values.

---

## 4. Known limitations

- **Accumulated drift.** Correspondences link consecutive frames only, and each match snaps to skeleton pixels. Small errors therefore accumulate, and tracked points can gradually slip along their tubes over long sequences. `frechet_pairs` substantially reduces the systematic part of this drift; some gradual slip remains.
- **Frame-0 points only.** `trace_intensities`, the Hilbert pipeline, the heatmaps and the kymographs follow points present in frame 0. Tubes that appear later are not tracked.
- **Topology changes.** Path matching handles one-to-one matches, one path splitting into several, and several paths merging into one. More complex rearrangements between two frames are forced into these cases.
- **Cached analysis steps.** The time-series methods reuse existing results instead of recomputing them; see [Time-series analysis](#time-series-analysis).
- **Image assumptions.** `processSkel` assumes 8-bit images of a dark, single connected organism on a light background, and uses fixed pixel sizes tuned to the original data.
- **Units.** All distances are in pixels and time in frames; frequencies depend on the frame interval `h`.
- **Memory.** Each frame stores its source image and mask, so long sequences of large images require substantial memory and disk space.
- **Experimental components.** `repair_flicker` and `frechet_pairs` are marked as pending review in the source.
