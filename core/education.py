"""Educational explanations for every operation (undergraduate Computer Engineering level)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Explanation:
    name: str
    definition: str
    formula: str
    why: str
    effect: str
    parameters: list[tuple[str, str]] = field(default_factory=list)
    expected: str = ""


EXPLANATIONS: dict[str, Explanation] = {
    "acquisition": Explanation(
        "Image Acquisition",
        "A digital image is a 2-D function f(x, y) sampled on a pixel grid and quantized to discrete "
        "intensity levels. Acquisition here means reading the stored MRI slice into memory as a matrix.",
        "f : {0..M−1} × {0..N−1} → {0..L−1},  L = 2ᵇ (b = bit depth, e.g. L = 256 for 8 bits)",
        "Every later operation needs the exact original data and its properties (size, channels, "
        "bit depth, intensity range) to choose correct parameters.",
        "None — the image is copied, not changed. The original is stored read-only so it can never be overwritten.",
        [("—", "No parameters. Information is read from the file.")],
        "An identical copy of the original with its statistics (size, range, mean, standard deviation).",
    ),
    "grayscale": Explanation(
        "Grayscale Conversion",
        "Maps a 3-channel colour pixel (R, G, B) to a single luminance value.",
        "Y = 0.299·R + 0.587·G + 0.114·B   (ITU-R BT.601, used by OpenCV)\n"
        "Average method: Y = (R + G + B) / 3",
        "MRI is a single-quantity modality (signal intensity). Images saved as RGB carry the same value "
        "three times; working on one channel removes redundancy and is required by most DIP operators.",
        "Colour information is discarded. If the three channels are already equal, values are unchanged.",
        [("Method", "Luminance weights follow human brightness perception; Average treats channels equally.")],
        "A single-channel 8-bit image. For grayscale-content MRI, pixel values are identical to the input.",
    ),
    "normalize": Explanation(
        "Intensity Normalization (Percentile / Min–Max)",
        "A linear point operation that stretches the observed intensity range [I_min, I_max] to a chosen "
        "output range [a, b].",
        "I'(x,y) = (I(x,y) − I_min) / (I_max − I_min) · (b − a) + a",
        "MRI intensities are not standardized between scanners and sessions. Normalization puts images "
        "on a common scale before comparison, thresholding or model input.",
        "Contrast increases when the original range is narrow. The histogram shape is preserved but "
        "stretched/shifted; relative order of intensities never changes.",
        [("Method", "Percentile 1–99 % ignores a few extreme pixels (skull, artefacts); min–max uses the "
                    "absolute minimum and maximum."),
         ("Measure in brain only", "Take the range from brain tissue, not skull and background."),
         ("Output min (a)", "Value assigned to the darkest pixel."),
         ("Output max (b)", "Value assigned to the brightest pixel.")],
        "Same structures, full use of the selected range. A single bright outlier pixel limits the stretch.",
    ),
    "resize": Explanation(
        "Resizing (Geometric Resampling)",
        "Changes the pixel grid size. New pixel values are estimated from neighbours by interpolation.",
        "Scale s = new / old.  Bilinear: f(x,y) ≈ weighted mean of the 4 nearest pixels;\n"
        "Bicubic: 16 neighbours; Area: average over the source area (anti-aliasing when shrinking).",
        "Standardizes image size (e.g. 224 × 224 for the ConvNeXt classifier) and reduces computation.",
        "Down-sampling loses fine detail and can cause aliasing; up-sampling cannot add information "
        "and produces smoothness (bilinear/bicubic) or blockiness (nearest).",
        [("Width / Height", "Target size in pixels."),
         ("Keep aspect ratio", "Fits the image inside the box without distortion."),
         ("Interpolation", "Trade-off between speed, sharpness and aliasing.")],
        "The image at the new dimensions; original and new sizes are reported.",
    ),
    "hist_eq": Explanation(
        "Histogram Equalization",
        "A global point transform that maps intensities through the cumulative distribution function (CDF) "
        "so the output histogram is approximately uniform.",
        "s_k = T(r_k) = (L − 1) · Σ_{j=0..k} p_r(r_j),   p_r(r_j) = n_j / (M·N)",
        "Increases global contrast of low-contrast MRI slices without manual parameter choice.",
        "Frequently used intensity ranges are spread apart. Large dark background areas in MRI dominate "
        "the CDF, so the background can be brightened and noise amplified.",
        [("—", "Parameter-free: the mapping is computed from the image histogram.")],
        "A higher-contrast image whose histogram is spread over the full 0–255 range.",
    ),
    "clahe": Explanation(
        "CLAHE — Contrast Limited Adaptive Histogram Equalization",
        "Equalizes the histogram separately in small tiles, clips each tile histogram at a limit to "
        "restrict noise amplification, and blends tiles with bilinear interpolation.",
        "For each tile: clip h(r) at β = clip_limit · (tile pixels / bins), redistribute the excess "
        "uniformly, then apply s = (L − 1)·CDF(r). Tile borders are bilinearly interpolated.",
        "MRI contrast varies across the brain. Local equalization reveals tissue boundaries better than "
        "global equalization while limiting the noise boost — common before segmentation.",
        "Local contrast increases; homogeneous regions stay smooth because the clip limit caps the slope "
        "of the mapping.",
        [("Clip limit", "Higher → stronger contrast and more noise; 1.0 ≈ almost no change."),
         ("Tile grid size", "More tiles → more local adaptation (and possible artefacts); fewer → closer to global.")],
        "Enhanced local detail with fewer over-brightened areas than global equalization.",
    ),
    "gaussian": Explanation(
        "Gaussian Filter",
        "A linear low-pass filter: convolution with a sampled 2-D Gaussian kernel.",
        "G(x,y) = (1 / 2πσ²) · exp(−(x² + y²) / 2σ²),   g = f * G",
        "Suppresses Gaussian-like (thermal) noise in MRI before edge detection or thresholding.",
        "Every pixel becomes a weighted mean of its neighbours. Noise drops, but edges also blur.",
        [("Kernel size", "Support of the kernel (odd). Should cover about ±3σ."),
         ("Sigma σ", "Spread of the Gaussian; larger σ → stronger smoothing.")],
        "A smoother image with lower detail (Laplacian variance decreases) and softened edges.",
    ),
    "median": Explanation(
        "Median Filter",
        "A non-linear order-statistic filter that replaces each pixel by the median of its neighbourhood.",
        "g(x,y) = median{ f(s,t) : (s,t) ∈ S_xy }",
        "Removes impulse (salt-and-pepper) noise and small artefacts while preserving edges better than averaging.",
        "Isolated outliers disappear; step edges are kept; thin lines narrower than half the window are removed.",
        [("Kernel size", "Window size (odd, ≥ 3). Larger windows remove bigger specks and more fine detail.")],
        "Impulse noise removed, edges largely sharp, small details possibly lost.",
    ),
    "bilateral": Explanation(
        "Bilateral Filter",
        "A non-linear edge-preserving smoothing filter whose weights depend on both spatial distance and "
        "intensity difference.",
        "g(p) = (1/W_p) Σ_q f(q) · G_σs(‖p − q‖) · G_σr(|f(p) − f(q)|)",
        "Smooths homogeneous tissue while keeping boundaries between tissues (and lesions) sharp.",
        "Neighbours with very different intensity get tiny weights, so smoothing does not cross edges.",
        [("Diameter", "Neighbourhood size in pixels."),
         ("Sigma colour (σr)", "How large an intensity difference is still averaged. Large → acts like Gaussian."),
         ("Sigma space (σs)", "How far away pixels still contribute.")],
        "Flat regions smoothed, edges preserved — at higher computational cost than Gaussian or median.",
    ),
    "sobel": Explanation(
        "Sobel Operator",
        "A first-derivative edge operator: convolution with two 3×3 kernels approximating ∂f/∂x and ∂f/∂y "
        "combined with smoothing in the perpendicular direction.",
        "Gx = [−1 0 1; −2 0 2; −1 0 1] * f,   Gy = [−1 −2 −1; 0 0 0; 1 2 1] * f\n"
        "|∇f| = √(Gx² + Gy²),   θ = atan2(Gy, Gx)",
        "Shows where intensity changes quickly — tissue boundaries, skull, lesion borders.",
        "Flat regions become dark; boundaries become bright in proportion to their contrast. "
        "Gx responds to vertical edges, Gy to horizontal edges.",
        [("Direction", "Horizontal derivative (Gx), vertical derivative (Gy) or the combined magnitude."),
         ("Kernel size", "1, 3, 5 or 7; larger kernels smooth more and respond to coarser edges.")],
        "A gradient-magnitude map (scaled to 0–255 for display). Edges are thick, not single-pixel.",
    ),
    "canny": Explanation(
        "Canny Edge Detector",
        "A multi-stage optimal edge detector: Gaussian smoothing → Sobel gradients → non-maximum "
        "suppression → double thresholding → edge tracking by hysteresis.",
        "Keep pixel if |∇f| ≥ T_high (strong) or T_low ≤ |∇f| < T_high and connected to a strong edge.",
        "Produces thin, connected, well-localized edge contours suitable for boundary analysis.",
        "Output is binary with 1-pixel-wide edges. Weak isolated responses (noise) are removed.",
        [("Lower threshold", "Minimum gradient for a weak edge; lower → more edges kept."),
         ("Upper threshold", "Gradient for a strong edge; typical ratio high:low ≈ 2:1 to 3:1."),
         ("Aperture", "Sobel kernel size used internally."),
         ("L2 gradient", "Use √(Gx²+Gy²) instead of |Gx|+|Gy| (more accurate, slightly slower).")],
        "A binary edge map; the edge-pixel percentage is reported.",
    ),
    "binary_threshold": Explanation(
        "Binary (Global) Thresholding",
        "Segments an image into foreground and background by comparing each pixel with a single value T.",
        "g(x,y) = 255 if f(x,y) > T, otherwise 0   (inverted: 255 if f ≤ T)",
        "The simplest segmentation; bright abnormal regions in some MRI sequences can be isolated "
        "when their intensity differs from surrounding tissue.",
        "Produces a two-level image; the result depends strongly on T and on non-uniform illumination.",
        [("Threshold T", "Intensity cut-off (0–255)."),
         ("Invert", "Selects dark instead of bright structures as foreground.")],
        "A binary mask. Note: bright regions are not necessarily tumours — skull and fat are also bright.",
    ),
    "otsu": Explanation(
        "Otsu's Thresholding",
        "Chooses the threshold automatically by maximizing the between-class variance of the two "
        "resulting pixel classes (equivalently minimizing the within-class variance).",
        "σ²_B(k) = ω₀(k)·ω₁(k)·[μ₀(k) − μ₁(k)]²,   T* = argmax_k σ²_B(k)",
        "Removes the guesswork of manual thresholding when the histogram is roughly bimodal "
        "(e.g. brain tissue vs background).",
        "Splits the histogram where the two classes are most separated.",
        [("Invert", "Swap foreground/background.")],
        "A binary image and the computed threshold T*, class weights, means and σ²_B.",
    ),
    "erosion": Explanation(
        "Erosion",
        "A morphological operation that shrinks foreground objects: a pixel stays foreground only if the "
        "structuring element fits completely inside the object.",
        "A ⊖ B = { z | (B)_z ⊆ A }   (grayscale: minimum filter over B)",
        "Removes small bright specks and detaches thinly connected objects.",
        "Objects get thinner by about the kernel radius per iteration; objects smaller than B vanish.",
        [("Kernel shape", "Rectangle, ellipse (isotropic) or cross."),
         ("Kernel size", "Larger → stronger erosion."),
         ("Iterations", "Repeated application ≈ erosion with a larger element.")],
        "Smaller, separated foreground regions; fewer noise pixels.",
    ),
    "dilation": Explanation(
        "Dilation",
        "Grows foreground objects: a pixel becomes foreground if the reflected structuring element "
        "touches the object.",
        "A ⊕ B = { z | (B̂)_z ∩ A ≠ ∅ }   (grayscale: maximum filter over B)",
        "Fills small holes and gaps and joins nearby fragments of the same structure.",
        "Objects grow by about the kernel radius per iteration; nearby objects may merge.",
        [("Kernel shape", "Rectangle, ellipse or cross."),
         ("Kernel size", "Larger → stronger growth."),
         ("Iterations", "Number of repetitions.")],
        "Larger, more connected foreground regions.",
    ),
    "opening": Explanation(
        "Opening",
        "Erosion followed by dilation with the same structuring element.",
        "A ∘ B = (A ⊖ B) ⊕ B",
        "Removes small objects and thin protrusions while keeping the size of larger objects.",
        "Noise blobs smaller than B disappear; remaining objects keep their approximate shape.",
        [("Kernel shape / size", "Objects that cannot contain B are removed."),
         ("Iterations", "Number of repetitions.")],
        "A cleaner mask with small speckles removed.",
    ),
    "closing": Explanation(
        "Closing",
        "Dilation followed by erosion with the same structuring element.",
        "A • B = (A ⊕ B) ⊖ B",
        "Fills small holes and narrow gaps inside objects and smooths their contours.",
        "Holes smaller than B are filled; object size is approximately preserved.",
        [("Kernel shape / size", "Gaps narrower than B are closed."),
         ("Iterations", "Number of repetitions.")],
        "Solid regions with smoother boundaries.",
    ),
    "connected_components": Explanation(
        "Connected-Component Labelling",
        "Assigns a unique label to each set of foreground pixels that are connected to each other "
        "(4-connectivity: N, S, E, W neighbours; 8-connectivity: also diagonals).",
        "Two-pass algorithm: provisional labels + union–find of equivalences, then relabelling. "
        "For each region: area = pixel count, bounding box, centroid (x̄, ȳ).",
        "Turns a binary mask into countable, measurable objects so regions can be filtered by size or shape.",
        "Each region is drawn in its own colour with a bounding box and a number. Regions smaller than "
        "the minimum area are discarded.",
        [("Connectivity", "8-connected merges diagonal neighbours; 4-connected splits them."),
         ("Minimum area", "Removes tiny regions (noise)."),
         ("Boxes / labels", "Drawing options only.")],
        "A labelled colour image and a table of regions. These are connected regions — not tumour detections.",
    ),
    "skull_strip": Explanation(
        "Skull Stripping (Brain Extraction)",
        "Separates brain tissue from skull, scalp, eyes and background so later steps work on the brain only. "
        "This is a classical 2-D approximation built from thresholding and morphology.",
        "head = fill(largest CC(I > 0.4·T_otsu)),  fg = (G_σ*I > 0.5·s·T_otsu) ∧ head\n"
        "brain = fill(dilate_k(largest central CC(erode_k(fg))))",
        "Skull and fat are very bright in T1 images and the background is black; both dominate histograms, "
        "equalization and thresholds. Removing them makes every intensity operation measure brain tissue.",
        "Pixels outside the mask become 0. The erosion cuts thin links between brain and skull; the dilation "
        "restores the brain border.",
        [("Erosion", "Size of the cut between skull and brain (% of the image). Larger separates better but "
                     "can split the brain."),
         ("Threshold scale", "Raises or lowers the tissue threshold (× 0.5·Otsu)."),
         ("Output", "Brain only, the outline drawn on the image, or the binary mask.")],
        "Works best on axial slices. Sagittal/coronal slices or tumours touching the skull may need tuning — "
        "always check the outline.",
    ),
    "bias_correction": Explanation(
        "Bias Field Correction (Homomorphic Filtering)",
        "MRI images often have a slow, smooth brightness variation (bias field) caused by the receiver coils. "
        "The image is modelled as I = B · R (bias × true tissue). Taking the logarithm turns the product into a "
        "sum, so the bias becomes a low-frequency component that a frequency-domain filter can suppress.",
        "z = ln(1 + I),  Z = F{z},  S = H·Z,  g = exp(F⁻¹{S}) − 1\n"
        "H(u,v) = (γH − γL)·[1 − exp(−D²(u,v) / 2D0²)] + γL",
        "Uneven shading makes the same tissue look brighter on one side, which breaks global thresholds and "
        "intensity comparisons. (Gonzalez & Woods, Ch. 4 — homomorphic filtering.)",
        "Low frequencies (shading) are multiplied by γL < 1, high frequencies (tissue detail) by γH > 1.",
        [("γL", "Gain for low frequencies — smaller removes more shading."),
         ("γH", "Gain for high frequencies — larger boosts tissue contrast."),
         ("Cut-off D0", "Boundary between 'shading' and 'detail' (% of the image size)."),
         ("Keep background black", "Fill the background with the brain mean before the FFT, then restore it.")],
        "More uniform white matter, the 'low-frequency shading' value in the Result tab decreases.",
    ),
    "window_level": Explanation(
        "Window / Level (Intensity Windowing)",
        "The display technique used by radiologists: only intensities inside a window [L − W/2, L + W/2] are "
        "stretched over the full grey scale; values outside are clipped to black or white.",
        "g = clip((I − (L − W/2)) / W · 255, 0, 255)",
        "Brain tissue occupies a narrow part of the intensity range. Windowing spends all grey levels on it, "
        "making subtle lesions visible.",
        "Narrow window = high contrast for a small range; wide window = less contrast, more range.",
        [("Auto", "Window = 1st–99th percentile of the brain region."),
         ("Level", "Centre of the window."), ("Width", "Size of the window.")],
        "Brain tissue uses the whole grey scale; skull/background saturate.",
    ),
    "gamma": Explanation(
        "Gamma (Power-Law) Correction",
        "A point operation that bends the intensity curve.",
        "s = 255 · (r / 255)^γ",
        "γ < 1 expands dark intensities (e.g. CSF, dark lesions); γ > 1 expands bright ones (e.g. enhancing "
        "tumour rim, FLAIR hyperintensity).",
        "Monotonic: the order of intensities never changes, only their spacing.",
        [("γ", "< 1 brightens, > 1 darkens, = 1 no change.")],
        "Dark or bright tissue becomes easier to distinguish, depending on γ.",
    ),
    "log": Explanation(
        "Log Transform",
        "Compresses the bright end of the range and expands the dark end.",
        "s = c · ln(1 + r),  c = 255 / ln(1 + r_max)",
        "Reveals detail hidden in dark regions; also used to display Fourier spectra.",
        "Strong brightening of dark pixels, little change for bright ones.",
        [("—", "c is computed automatically so that the brightest pixel maps to 255.")],
        "A brighter image with visible detail in dark areas.",
    ),
    "unsharp": Explanation(
        "Unsharp Masking / High-boost Filtering",
        "Adds a multiple of the image's fine detail (image minus its blurred copy) back to the image.",
        "mask = I − G_σ * I,   g = I + k · mask   (k = 1 unsharp masking, k > 1 high-boost)",
        "Sharpens tumour borders, gyri and ventricles that were softened by acquisition or denoising.",
        "Edges get stronger; noise is amplified too, so denoise first.",
        [("Blur σ", "Scale of the details that are boosted."), ("Amount k", "How strongly they are added."),
         ("Brain region only", "Leave skull and background unchanged.")],
        "Crisper boundaries; the detail measure (Laplacian variance) increases.",
    ),
    "laplacian_sharpen": Explanation(
        "Laplacian Sharpening",
        "The Laplacian (second derivative) is large at intensity changes; subtracting it sharpens edges.",
        "∇²I = I(x+1,y) + I(x−1,y) + I(x,y+1) + I(x,y−1) − 4I(x,y)   (4-neighbour)\n"
        "g = I − c · ∇²I",
        "A classic spatial-domain sharpening filter from the course.",
        "Edges and fine texture are emphasised; uniform areas are unchanged.",
        [("Kernel", "4- or 8-neighbour Laplacian."), ("Strength c", "Weight of the Laplacian.")],
        "Sharper image; noise is also emphasised.",
    ),
    "frequency": Explanation(
        "Frequency-Domain Filtering (FFT)",
        "The image is transformed with the 2-D Fourier transform, multiplied by a filter H(u,v) and "
        "transformed back. Low frequencies = smooth shading, high frequencies = edges and noise.",
        "G(u,v) = H(u,v) · F(u,v),  g = F⁻¹{G}\n"
        "Ideal: H = 1 if D ≤ D0;  Butterworth: H = 1 / (1 + (D/D0)^{2n});  Gaussian: H = exp(−D²/2D0²)\n"
        "High-pass: H_HP = 1 − H_LP",
        "Shows the link between spatial filters and frequencies; low-pass removes noise, high-pass extracts "
        "edges. The spectrum view shows what the filter keeps.",
        "The ideal filter rings (Gibbs artefact); Butterworth and Gaussian do not or much less.",
        [("Filter", "Ideal, Butterworth (n = 2) or Gaussian."), ("Type", "Low-pass or high-pass."),
         ("Cut-off D0", "Radius in % of the image size."), ("Show", "Filtered image or log-magnitude spectrum.")],
        "Smoother (low-pass) or edge-only (high-pass) image, or the filtered spectrum.",
    ),
    "tophat": Explanation(
        "Top-hat Contrast Enhancement",
        "Morphological operations that extract small bright (white top-hat) or dark (black top-hat) details "
        "relative to a structuring element.",
        "White top-hat: T_w = I − (I ∘ B)   (opening)\nBlack top-hat: T_b = (I • B) − I   (closing)\n"
        "Enhanced: g = I + T_w − T_b",
        "Small bright lesions and dark sulci/ventricles are emphasised while large smooth regions stay the same.",
        "Detail smaller than the element is boosted; larger structures are unaffected.",
        [("Mode", "Enhanced image or one of the top-hat maps."),
         ("Element size", "Details smaller than this are treated as 'detail'.")],
        "Higher local contrast of small structures.",
    ),
    "nlmeans": Explanation(
        "Non-Local Means Denoising",
        "Each pixel is replaced by a weighted mean of pixels whose surrounding PATCHES look similar, searched "
        "in a window — not only its direct neighbours.",
        "NL(I)(p) = Σ_q w(p,q) I(q),   w(p,q) = exp(−‖P(p) − P(q)‖² / h²) / Z(p)",
        "MRI noise (Rician) is removed while repeated textures and tissue borders are kept; NLM is a standard "
        "MRI denoising method.",
        "Much better edge preservation than Gaussian at the same noise reduction; slower.",
        [("Strength h", "Higher removes more noise but can smooth fine detail."),
         ("Patch size", "Size of the compared patches."), ("Search window", "Where similar patches are searched.")],
        "Cleaner tissue, sharp borders. The estimated noise σ in the Result tab drops.",
    ),
    "anisotropic": Explanation(
        "Anisotropic Diffusion (Perona–Malik)",
        "Iterative smoothing that diffuses intensity inside regions but stops at edges, because the diffusion "
        "coefficient falls where the gradient is large.",
        "I ← I + λ Σ_{N,S,E,W} c(|∇I|)·∇I\nc(g) = exp(−(g/κ)²)   or   c(g) = 1 / (1 + (g/κ)²)",
        "Classic edge-preserving MRI filter: smooths white matter and tumour interior, keeps their boundaries.",
        "More iterations = smoother regions. Gradients larger than κ are treated as edges.",
        [("Iterations", "Number of diffusion steps."), ("κ", "Edge threshold."),
         ("λ", "Step size (≤ 0.25 for stability)."), ("Conduction", "Exponential favours high-contrast edges; "
                                                                  "rational favours wide regions.")],
        "Piecewise-smooth image with preserved edges.",
    ),
    "log_edges": Explanation(
        "Laplacian of Gaussian (Marr–Hildreth)",
        "Smooth with a Gaussian, take the Laplacian, and mark zero crossings as edges.",
        "LoG = ∇²(G_σ * I);  edges where LoG changes sign with a strong slope",
        "Second-derivative edge detector — closed contours, compared with Sobel (first derivative) and Canny.",
        "Larger σ finds coarser boundaries and ignores noise.",
        [("σ", "Scale of the Gaussian."), ("Output", "Zero-crossing edges or the LoG magnitude.")],
        "Thin closed contours around regions.",
    ),
    "region_growing": Explanation(
        "Region Growing",
        "Starts from a seed pixel and adds connected neighbours whose intensity is within a tolerance of the "
        "seed — a classical region-based segmentation.",
        "R₀ = {seed};  R_{k+1} = R_k ∪ {q ∈ N(R_k) : |I(q) − I(seed)| ≤ T}",
        "A user-guided way to outline a homogeneous region such as a tumour. The result is a binary mask that "
        "can be compared with the expert mask (Dice / IoU).",
        "Too large a tolerance leaks into neighbouring tissue; too small leaves holes.",
        [("Seed x, y", "Click the region in the Before image."), ("Tolerance ±", "Allowed intensity difference."),
         ("Connectivity", "4- or 8-neighbours.")],
        "A white region on black — a DIP mask, not a diagnosis.",
    ),
    "kmeans": Explanation(
        "K-means Intensity Clustering",
        "Groups pixels into k clusters by intensity, minimising the distance to the cluster centres.",
        "minimise Σ_i Σ_{x∈C_i} (I(x) − μ_i)²,   iterate: assign to nearest μ, update μ",
        "Separates tissue classes (CSF, grey matter, white matter, lesion) without manual thresholds.",
        "Clusters are sorted dark → bright; the brightest cluster is often an enhancing lesion or fat but not "
        "necessarily tumour.",
        [("Clusters k", "Number of tissue classes."), ("Brain region only", "Cluster brain pixels only."),
         ("Output", "Colour label map or one cluster as a mask.")],
        "A colour-coded tissue map, or a binary mask usable for Dice / IoU.",
    ),
    "asymmetry": Explanation(
        "Hemispheric Asymmetry Map",
        "The left and right hemispheres of a healthy axial slice are roughly mirror images. The slice is "
        "mirrored around the midline and the absolute difference is shown.",
        "A(x,y) = |G_σ*I(x,y) − G_σ*I(2·x_m − x, y)|   inside the brain",
        "A tumour usually breaks the symmetry, so it appears as a hot spot — on both sides, because the "
        "difference is symmetric.",
        "Head tilt and normal anatomical differences also produce asymmetry.",
        [("Midline", "Brain centre (mask centroid) or image centre."), ("Smoothing σ", "Suppresses noise."),
         ("Output", "Overlay on the image or the map alone.")],
        "A heat map with the asymmetry index in the Result tab.",
    ),
    "preset_mri": Explanation(
        "MRI Enhancement Preset",
        "A ready-made chain of the brain-specific steps in the order used in MRI preprocessing pipelines.",
        "I → skull stripping → bias-field correction (homomorphic) → non-local means → CLAHE (brain only)",
        "Each step prepares the next: removing skull/background makes the bias estimate and CLAHE measure brain "
        "tissue only; correcting shading before denoising keeps NLM from treating shading as structure.",
        "Uniform, denoised brain with higher local contrast and a black background.",
        [("Skull stripping first", "Untick for images that are already skull-stripped."),
         ("Denoise strength h", "Non-local means strength."), ("CLAHE clip limit", "Local contrast limit.")],
        "One history entry; the Result tab lists each step and its time.",
    ),
    "ai": Explanation(
        "ConvNeXt V2 Tiny Image Classification (fine-tuned)",
        "A convolutional neural network with four stages of depthwise 7×7 convolutions, LayerNorm, "
        "an inverted-bottleneck MLP and Global Response Normalization (GRN). Global average pooling and a "
        "linear layer give one score (logit) per class; softmax turns the scores into probabilities.",
        "p_k = exp(z_k) / Σ_j exp(z_j);  prediction = argmax_k p_k.  "
        "Grad-CAM: α_c = mean over (x, y) of ∂z_pred/∂A_c,  map = ReLU(Σ_c α_c · A_c), "
        "upsampled to the image and scaled to 0–1.",
        "Learned features capture texture, shape and location patterns that separate glioma, meningioma and "
        "pituitary tumours from normal slices — something intensity thresholds cannot do.",
        "Four class probabilities (glioma, meningioma, no tumour, pituitary tumour) for the WHOLE slice, plus "
        "an optional Grad-CAM heatmap of the regions that drove the decision. It does not outline the tumour, "
        "and it is a model prediction, not a diagnosis.",
        [("Input image", "Original slice recommended — the model was trained on unprocessed images."),
         ("Grad-CAM", "Adds the attention heatmap (one extra backward pass)."),
         ("Outline ≥ level", "Draws the border of the high-attention area — still not a tumour boundary."),
         ("Opacity", "Display only — how strongly the heatmap is blended onto the image.")],
        "Predicted class with its confidence, all four probabilities, and the Grad-CAM heatmap / overlay.",
    ),
}

STAGE_NOTES: dict[str, str] = {
    "noise": (
        "How the three filters differ\n"
        "• Gaussian — linear weighted average. Good for Gaussian noise; blurs edges equally.\n"
        "• Median — non-linear rank filter. Best for salt-and-pepper noise; keeps step edges.\n"
        "• Bilateral — weights by distance and intensity similarity. Smooths flat tissue but keeps "
        "boundaries; slowest of the three.\n"
        "Use “Compare all three” to see them side by side with the current parameters."
    ),
    "morphology": (
        "Erosion and dilation are the two basic operators; opening (erode → dilate) removes small "
        "objects, closing (dilate → erode) fills small holes. They are designed for binary images — "
        "apply Thresholding first."
    ),
    "components": (
        "Connected components count and measure regions of a binary image. They are not tumour detections."
    ),
}


def explanation_for(op_id: str) -> Explanation | None:
    return EXPLANATIONS.get(op_id)
