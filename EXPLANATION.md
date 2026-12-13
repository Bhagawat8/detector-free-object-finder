# Technical Explanation — Detector-Free Object Finder

## 1. How the Image Is Searched (`src/region_search.py`)
- Border pixels provide both a fitted 2D CIELAB illumination plane (median/MAD normalized) and a `12x12x12` 3D border histogram. A `5x5` median filter suppresses tabletop grain in color maps while a `3x3` median preserves crisp `2px` carton outlines for `Scharr` gradient closure. Outer contours are filled **before** morphological opening so white specular highlights and neutral box interiors stay solid while dark cast shadows are damped.
- Adjacent items are split along internal CIELAB gradients + `Black-Hat` dark crevices inside an attenuated Euclidean distance transform + marker-controlled watershed (guarded by a minimum valley-depth test so single bottles and cartons stay intact).
- In 1-shot mode (`src/pipeline.py`), oversized multi-item stacks (`> 1.95x` reference area) trigger `_split_oversized_with_prototypes`, combining circularly smoothed HSV/LAB color affinity, blur-smoothed crown peaks, seam distance transforms, and multi-scale `L*` shading correlation before watershed + same-class overlap deduplication.

## 2. How Each Region Is Described (`src/descriptors.py`)
- **Color:** Saturation-weighted, glare-filtered 12-bin HSV Hue histogram + CIELAB `(a*, b*)` medians and opponent chroma angle.
- **Texture:** Vectorized 8-neighbor rotation-invariant uniform Local Binary Pattern (10 bins) over the interior + Laplacian high-frequency roughness.
- **Shape & Edge:** 8-bin HOG edge orientation histogram, circularity, convexity solidity, bounding aspect ratio, and normalized area.

## 3. How a Match Is Decided (`src/matcher.py`)
- **1-Shot Enrollment Mode:** Operators supply one or more reference bounding boxes (supporting multi-color SKU variants, e.g., red + green apples). Chromatic items trigger a backup circular-Hue + CIELAB backprojection scan, while achromatic white/gray cartons use multi-scale `cv2.matchTemplate` edge matching. Candidates are scored against weighted color, texture, edge, and shape cues and filtered by NMS + same-class deduplication.
- **Unsupervised Discovery Fallback:** Without reference boxes, `cv2.kmeans` + Silhouette scoring automatically discovers distinct object groups using either the `balanced` or `shape_texture` feature profile.
