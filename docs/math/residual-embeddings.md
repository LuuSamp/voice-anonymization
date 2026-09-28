# Residual embedding mathematics

Canonical formulas for Difficulty Error-map residual embeddings.

**Default (export / catalog):** `residual_logmel_stats_v2` (128-d).  
**Code:** [`src/evaluation/features/embedder.py`](../src/evaluation/features/embedder.py)  
**Reproduce diagnostics:** `python scripts/evaluation/diagnose_residual_embeddings.py` writes `results/residual_embedding_diagnostics.json` locally.

---

## Shared front-end

### 1. Align and residual

Let $y_{\mathrm{ref}}$ and $y_{\mathrm{est}}$ be mono waveforms at sample rate $f_s = 16000\,\mathrm{Hz}$. After length align (pad/trim to common $N$):

$$
r[n] = y_{\mathrm{est}}[n] - y_{\mathrm{ref}}[n],
\quad n = 0, \ldots, N-1.
$$

The mix is **not** used. Sign is estimation-minus-reference (error of the separator output).

### 2. STFT magnitude

Default `StftParams`:

| Symbol | Value | Role |
|--------|------:|------|
| $f_s$ | 16000 | sample rate |
| $N_{\mathrm{fft}}$ | 1024 | FFT size |
| $H$ | 256 | hop |
| $B$ | 512 | kept frequency bins ($\approx N_{\mathrm{fft}}/2$) |
| center | true | reflect-pad $N_{\mathrm{fft}}/2$ each side |

Complex STFT $X[k,t]$ → magnitude $M[k,t] = \lvert X[k,t]\rvert$ with shape $(B, T)$.

### 3. Mel filterbank (HTK)

$M_{\mathrm{mel}} = 64$ triangular filters spanning $0 \to f_s/2$. Mel / Hz:

$$
\mathrm{mel}(f) = 2595 \log_{10}\left(1 + \frac{f}{700}\right)
$$

$$
f(\mathrm{mel}) = 700\left(10^{\mathrm{mel}/2595} - 1\right)
$$

Place $M_{\mathrm{mel}}+2$ mel points, map to Hz, then to FFT bin indices

$$
\left\lfloor \frac{(N_{\mathrm{fft}}+1)\, f}{f_s} \right\rfloor.
$$

Filter $i$ is a triangle on bins $[\mathrm{left}_i,\ \mathrm{center}_i,\ \mathrm{right}_i]$.

Weight matrix $W \in \mathbb{R}^{M_{\mathrm{mel}} \times B}$. Mel energies:

$$
E[m,t] = \sum_{k=0}^{B-1} W[m,k]\, M[k,t].
$$

### 4. Log-mel spectrogram

$$
L[m,t] = \log\bigl(E[m,t] + \varepsilon\bigr),
\quad \varepsilon = 10^{-10}.
$$

Shape of $L$: $(M_{\mathrm{mel}}, T) = (64, T)$. All residual variants pool from this matrix.

### 5. Residual log-energy (scalar)

Used by energy / bands variants:

$$
e(r) = \log\left(
  \frac{1}{N}\sum_{n=0}^{N-1} r[n]^2 + \varepsilon_e
\right),
\quad \varepsilon_e = 10^{-12}.
$$

---

## Pooling operators

Time mean and (population) std over frames $t = 1,\ldots,T$ for each mel band $m$:

$$
\mu[m] = \frac{1}{T}\sum_{t} L[m,t]
$$

$$
\sigma[m] = \sqrt{
  \frac{1}{T}\sum_{t}\bigl(L[m,t] - \mu[m]\bigr)^2
}.
$$

(Numpy `std` default: divisor $T$, not $T-1$.)

Low / high mel halves ($M_{\mathrm{mel}}$ even). With $M = M_{\mathrm{mel}}$:

$$
L_{\mathrm{lo}} = L[0 : M/2,\ :],
\quad
L_{\mathrm{hi}} = L[M/2 : M,\ :],
$$

i.e. the first and second halves of the mel axis.

L2 normalize (v1 only):

$$
\mathrm{L2}(v) =
\begin{cases}
\dfrac{v}{\lVert v\rVert_2} & \text{if }\lVert v\rVert_2 \ge 10^{-12}, \\[0.6em]
0 & \text{otherwise.}
\end{cases}
$$

---

## Embedder variants (`model_id`)

### `residual_logmel_v1` (legacy baseline) — dim 64

$$
v_{\mathrm{v1}} = \mathrm{L2}(\mu) \in \mathbb{R}^{64}.
$$

**Effect:** unit spectrum *shape* only. Residual energy is discarded → layout and `voice_sdr` are intentionally decoupled (and empirically weakly correlated).

### `residual_logmel_stats_v2` (**default**) — dim 128

$$
v_{\mathrm{stats}} =
\begin{bmatrix}
\mu \\
\sigma
\end{bmatrix}
\in \mathbb{R}^{128}
\quad\text{(no L2).}
$$

Layout: indices $0,\ldots,63$ = per-mel mean; $64,\ldots,127$ = per-mel std over time.

**Effect:** keeps temporal burstiness in $\sigma$ and overall level in $\lVert\mu\rVert$ so PCA can use residual magnitude. UMAP still uses `metric=cosine` (scale-invariant neighborhoods).

### `residual_logmel_energy_v2` — dim 65

$$
v_{\mathrm{energy}} =
\begin{bmatrix}
\mu \\
e(r)
\end{bmatrix}
\in \mathbb{R}^{65}
\quad\text{(no L2).}
$$

### `residual_logmel_bands_v2` — dim 129

$$
v_{\mathrm{bands}} =
\begin{bmatrix}
\mu_{\mathrm{lo}} \\
\sigma_{\mathrm{lo}} \\
\mu_{\mathrm{hi}} \\
\sigma_{\mathrm{hi}} \\
e(r)
\end{bmatrix}
\in \mathbb{R}^{129}.
$$

Each of $\mu_{\mathrm{lo}}$, $\sigma_{\mathrm{lo}}$, $\mu_{\mathrm{hi}}$, $\sigma_{\mathrm{hi}}$ has length $32$. Optional `include_energy=False` drops $e(r)$ → dim 128.

### Rejected intermediate (do not use)

Early sketch $\mathrm{L2}(\mu) \oplus [e(r)]$: when $e(r)$ is near-constant across clips, pairwise cosine on the concatenated vector collapses toward $1$ (energy dimension dominates the unit shape). Final energy/bands keep **unnormalized** $\mu$ (or band pools) so scales stay coherent for PCA.

---

## Projection (Error map)

Stored vectors $X \in \mathbb{R}^{n \times d}$ per separator model (`fit=per_model`).

| Method | Input | Output keys | Notes |
|--------|-------|-------------|--------|
| PCA | raw $X$ (centered) | `emb_x`, `emb_y` | Uses magnitude; PC1 can track energy / SDR |
| UMAP-8 | same $X$, `metric=cosine`, $k=8$, `min_dist=0.05`, seed 42 | `umap8_*` | Cosine ⇒ shape neighborhoods; ignores global scale |
| UMAP-15 | cosine, $k=15$, `min_dist=0.1`, seed 42 | `umap15_*` | Broader neighborhoods |

Pipeline sketch:

```text
y_est, y_ref
  → align → r = est − ref
  → STFT |·| → mel W → L = log(E+ε)
  → pool by model_id → v ∈ R^d
  → per model: PCA / UMAP-8 / UMAP-15 → emb_* / umap*
```

---

## Geometry diagnostics (definitions)

For unit-free comparison of rows $x_i \in \mathbb{R}^d$, let

$$
\hat{x}_i = \frac{x_i}{\lVert x_i\rVert_2}
$$

(skip if the norm is tiny). Cosine similarity and distance:

$$
s_{ij} = \hat{x}_i^{\top} \hat{x}_j,
\quad
d_{ij} = 1 - s_{ij}.
$$

| Statistic | Definition |
|-----------|------------|
| Mean pairwise cosine | mean of $s_{ij}$ for $i < j$ |
| Median NN cosine | median over $i$ of similarity to the 1st nearest neighbor |
| Cos-dist to $k$-th NN | median over $i$ of $1 - s$ to the $k$-th nearest neighbor |
| Tier centroid cosine | mean pairwise cosine among L2-normalized tier means (Sparse / Moderate / Dense) |
| corr(PC$j$, $m$) | Pearson correlation of PC$j$ coords with metric $m$ (`voice_sdr`, `band_sdr_gap`) |

Re-run: `scripts/evaluation/diagnose_residual_embeddings.py`.

---

## Measured values (2026-09-11 catalog audio)

$n = 60$ clips per separator. Full JSON: [`results/residual_embedding_diagnostics.json`](../results/residual_embedding_diagnostics.json).

Column shortcuts: **cos** = mean pairwise cosine; **NN** = median 1-NN cosine; **d3/d8** = median cos-dist to 3rd / 8th NN; **tier** = mean inter-tier centroid cosine; **PC1–SDR** / **PC1–gap** = Pearson corr of PC1 with `voice_sdr` / `band_sdr_gap`.

### `unet_snr`

| `model_id` | $d$ | cos | NN | d3 / d8 | tier | PC1–SDR | PC1–gap |
|------------|----:|----:|---:|--------:|-----:|--------:|--------:|
| `residual_logmel_v1` | 64 | 0.969 | 0.997 | 0.0054 / 0.0078 | 0.997 | +0.120 | −0.362 |
| **`residual_logmel_stats_v2`** | **128** | **0.966** | **0.993** | **0.0095 / 0.0135** | **0.996** | **−0.296** | **+0.240** |
| `residual_logmel_energy_v2` | 65 | 0.969 | 0.997 | 0.0051 / 0.0073 | 0.996 | +0.293 | −0.234 |
| `residual_logmel_bands_v2` | 129 | 0.967 | 0.993 | 0.0094 / 0.0130 | 0.996 | −0.295 | +0.241 |

### `unet_sources`

| `model_id` | $d$ | cos | NN | d3 / d8 | tier | PC1–SDR | PC1–gap |
|------------|----:|----:|---:|--------:|-----:|--------:|--------:|
| `residual_logmel_v1` | 64 | 0.977 | 0.999 | 0.0018 / 0.0027 | 0.997 | +0.187 | +0.073 |
| `residual_logmel_stats_v2` | 128 | 0.968 | 0.997 | 0.0037 / 0.0054 | 0.997 | −0.125 | −0.018 |
| `residual_logmel_energy_v2` | 65 | 0.972 | 0.999 | 0.0021 / 0.0033 | 0.998 | +0.163 | +0.031 |
| `residual_logmel_bands_v2` | 129 | 0.963 | 0.997 | 0.0040 / 0.0060 | 0.997 | −0.127 | −0.018 |

### Read

- **Winner:** `stats_v2` — on `unet_snr`, $\lvert\mathrm{corr}(\mathrm{PC1},\mathrm{SDR})\rvert$ rises $0.12 \to 0.30$; cosine only slightly less collinear. Prefer simplest among near-ties with energy/bands.
- Cosine $\gtrsim 0.96$ and tier centroids $\approx 0.996$ remain: **not** a solved failure-mode map.
- Sign of PC1↔SDR flips with orientation of the PC; use absolute correlation for “layout tracks quality.”
- UMAP neighborhoods stay shape-driven (cosine); PCA is where magnitude helps.

---

## Catalog metadata

`UI/public/difficulty.json` → `embedding`:

```json
{
  "available": true,
  "dim": 128,
  "model_id": "residual_logmel_stats_v2",
  "projection": "pca",
  "fit": "per_model",
  "projections": { "pca": {}, "umap8": {}, "umap15": {} }
}
```

A/B legacy: `python scripts/evaluation/export_difficulty_catalog.py --embedder residual_logmel_v1` (requires full re-embed, not `--reproject` alone when `model_id`/dim change).
