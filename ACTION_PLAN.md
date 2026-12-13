# Action Plan — Detector-Free New-SKU Finder

1. **Spatial Background, Cluttered Borders & Shadow Lift:** Fit a trimmed 2D CIELAB lighting plane + `12x12x12` border histogram (or user `--bg` / **BG Swatch** for overflowing scenes), adding chroma-gated dark-shadow lifting and `5x5`/`3x3` dual-median noise vs edge filtering.
2. **Touching & Stacked-Cluster Separation:** Separate touching objects via CIELAB gradient + Black-Hat dark-crease watershed, plus a fast `0.5x` pyramid 1-shot cluster splitter (`crown` + seam distance + `L*` shading) and same-class overlap deduplication.
3. **Classical Region Descriptors & ORB Keypoints:** Extract glare-filtered HSV hue + CIELAB `(a*, b*)`, vectorized rotation-invariant 10-bin LBP + Laplacian roughness, 8-bin HOG edge orientation, shape metrics, and full-image `ORB` descriptors for printed labels/logos.
4. **Zero-Training Matching & False-Positive Guard:** Support 1-shot reference enrollment (multi-variant SKUs, colorless white-carton `matchTemplate` edge matching, ORB Hamming ratio support, CIELAB chroma glare rejection, scale gating) plus unsupervised K-Means + Silhouette discovery.
5. **Interactive Web Studio & CLI:** Provide FastAPI interactive sample/BG drawing, matching-focus selection, segmentation preview, and PNG/JSON export.
