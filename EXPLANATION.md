# Technical Explanation — Detector-Free Object Finder

## 1. How the Image Is Searched (`src/region_search.py`)
- Border perimeter pixels (or an optional user-marked interior background swatch `--bg` / **BG Swatch** when aisles or bins crowd image edges) supply both a trimmed 2D CIELAB lighting plane and a `12x12x12` 3D background histogram.
- A `5x5` median filter suppresses tabletop grain in color maps while a `3x3` median preserves crisp `2px` carton outlines for `Scharr` gradient closure. Chroma-gated shadow lifting captures dimly lit colored items (such as dark maroon apples against neutral walls) while dull gray cast shadows remain damped, and outer contours fill before opening so glossy highlights stay solid.
- Adjacent items split along internal CIELAB gradients + `Black-Hat` dark crevices inside an attenuated Euclidean distance transform + marker-controlled watershed (with a valley-depth guard). In 1-shot mode (`src/pipeline.py`), oversized multi-item stacks (`> 1.95x` reference area) run `_split_oversized_with_prototypes` using a fast `0.5x` pyramid `L*` shading match, circular HSV/LAB color affinity, smoothed crown peaks, seam distance watershed, and same-class overlap deduplication.

## 2. How Each Region Is Described (`src/descriptors.py`)
- **Color:** Saturation-weighted, glare-filtered 12-bin HSV Hue histogram + CIELAB `(a*, b*)` medians and opponent chroma angle.
- **Texture & Pattern Keypoints:** Vectorized 8-neighbor rotation-invariant uniform Local Binary Pattern (10 bins) over the interior, Laplacian high-frequency roughness, and full-image vectorized `ORB` descriptors for printed logos/labels.
- **Shape & Edge:** 8-bin HOG edge orientation histogram, circularity, convexity solidity, bounding aspect ratio, and normalized area.

## 3. How a Match Is Decided (`src/matcher.py`)
- **1-Shot Enrollment Mode:** Operators enroll one or more sample boxes (supporting multi-color SKU variants). Chromatic SKUs run circular-Hue + CIELAB backprojection; neutral white/gray cartons use multi-scale `cv2.matchTemplate` edge matching; rotated patterned labels get `BFMatcher` Hamming ratio-test ORB reinforcement; and CIELAB chroma purity + scale-bounds gating reject metallic rail reflections and specks.
- **Unsupervised Discovery Fallback:** Without reference boxes, `cv2.kmeans` + Silhouette scoring automatically discovers product groups under either `balanced` or `shape_texture` profiles.
