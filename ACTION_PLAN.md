# Short Plan of Action — Detector-Free New-SKU Finder

1. **Spatial Background & Foreground Search:** Fit a trimmed 2D CIELAB lighting plane from border pixels to resist uneven tabletop illumination, score chroma + gradient saliency while damping pure luminance shadows, and extract foreground proposals.
2. **Touching-Item Separation:** Attenuate Euclidean distance transform along internal CIELAB color/edge seams and apply marker-controlled watershed with a ridge-valley check so touching items separate without splitting single elongated bottles or cartons.
3. **Lightweight Classical Region Descriptors:** Compute glare-filtered HSV hue histograms, CIELAB opponent medians and angles, vectorized 8-neighbor rotation-invariant uniform LBP + Laplacian roughness texture, and contour shape metrics (`circularity`, `solidity`, `aspect_ratio`).
4. **Zero-Training Matching:** Support 1-shot reference enrollment (drag a box or pass a sample patch) via weighted Bhattacharyya + LAB + LBP + shape similarity + NMS, and automatic unsupervised K-Means + Silhouette clustering when no reference is given.
5. **Interactive Studio & Edge Deployment:** Expose a FastAPI web studio with live sample drawing, segmentation mask preview, descriptor breakdown table, JSON/PNG export, and CLI runner.
