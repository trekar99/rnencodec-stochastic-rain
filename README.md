# rnencodec-stochastic-rain

A stress test of the [RNeNcodec](https://github.com/lonce/RNeNcodec) autoregressive audio model on parametric stochastic textures. The project conditions a GRU-based neural audio codec on a continuous, bidimensional parametric space of heavy rain — a purely stochastic Poisson process converging to colored Gaussian noise — and evaluates the system's ability to handle unstructured noise at both the discrete (codebook) and continuous (latent) levels.

The accompanying paper is included in this repository: [`rnencodec-stochastic-rain.pdf`](rnencodec-stochastic-rain.pdf).

---

## Research summary

Neural audio codecs such as EnCodec are primarily optimized for structured signals (speech, music). This project investigates what happens when such a system is forced to represent broadband, non-harmonic stochastic environmental noise. Two continuous physical parameters define the space:

- **Rainfall rate** (2–120 mm/h): controls event density, overall amplitude, and excitation of metallic resonances.
- **Drop diameter** (0.5–5.0 mm): controls spectral tilt, crossfading energy between high-frequency hiss and low-mid bands.

Long-term temporal modulations (wind gusts) are driven by independent **Ornstein-Uhlenbeck processes** with relaxation times of 8–14 s, explicitly challenging the model's temporal receptive field.

**Key findings:**

- **Codebook collapse.** At the coarsest RVQ level (q=0), EnCodec uses only 8.5% of its 1024-token vocabulary. The single most frequent token accounts for 30.48% of all occurrences. The discrete vocabulary is poorly suited to non-harmonic Poisson noise.
- **Continuous latent success.** Despite the discrete collapse, the 128-dimensional continuous latent space captures macroscopic temporal structure. PCA shows PC1 correlates with rainfall rate at r=+0.920 (Pearson). Autocorrelation of detrended latents recovers a relaxation time of ~3.43 s, consistent with the OU wind modulations imposed during synthesis.
- **Audible artifacts.** Low-density generations (light drizzle, ~10 mm/h) exhibit severe phase distortion and metallic chirping. Dense signals (heavy rain, ~110 mm/h) partially mask these artifacts. The system's conditioning successfully drives macroscopic geometry; the codec introduces unavoidable phase artifacts at the micro level.

---

## Repository structure

The project is organized into three numbered, self-contained modules and a shared output folder:

```
rnencodec-stochastic-rain/
├── 01_dataset/                     # DSP synthesis: generate the rain dataset
├── 02_rnencodec/                   # RNeNcodec model: training and inference
├── 03_encodec/                     # Standalone EnCodec latent-space analysis
├── output_samples/                 # Pre-generated audio examples
├── rnencodec-stochastic-rain.pdf   # Research paper
└── LICENSE
```

Each module has its own environment and README. They are designed to be run independently in order.

---

## Module 01 — Dataset generation

**Path:** `01_dataset/`

A purely algorithmic DSP rain synthesizer. No samples, no ML, no external audio libraries — only `numpy` and `scipy`. The output is a 12-minute dataset (4 × 3-minute WAV files) with paired CSV annotations at 75 fps.

### Synthesis model

Rain is modeled as a Poisson process. As the rate parameter increases, the superposition of drop impacts converges to colored Gaussian noise. Four decorrelated noise layers are mixed:

1. **Rain body** — 6-band filterbank (120 Hz – 11 kHz) crossfaded by `drop_diameter`.
2. **Metal resonance** — five narrow bandpass filters at 1180, 2740, 4410, 6200, and 8350 Hz (modal frequencies of 0.5 mm galvanized steel).
3. **Splash / runoff** — low-passed noise (< 200 Hz) gated above ~20% intensity, modulated by an OU process (τ ≈ 14 s).
4. **HF spatter** — bandpassed noise (5–11.5 kHz) for fine secondary droplets.

All layers are modulated by independent Ornstein-Uhlenbeck processes to produce organic, non-periodic loudness variation (slow gusts at τ ≈ 8 s, micro-gusts at τ ≈ 1.5 s, spectral drift at τ ≈ 5 s).

### Parameter coverage

Each of the four files sweeps the 2D parameter space with a different trajectory:

| File | `rainfall_rate` | `drop_diameter` |
|------|-----------------|-----------------|
| 01 | Linear ramp 0 → 1 | Sine arch (peaks mid-file) |
| 02 | 2-cycle sinusoid | Linear ramp 1 → 0 |
| 03 | 3-cycle sinusoid | 2-cycle cosine (phase-shifted) |
| 04 | Linear ramp 1 → 0 | 4-cycle sinusoid |

### Technical specs

| Property | Value |
|----------|-------|
| Sample rate | 24 000 Hz |
| Format | WAV, 32-bit float |
| Total duration | 12 min (4 × 3 min) |
| Annotation rate | 75 fps |
| Frames per file | 13 500 |

### Usage

```bash
pip install numpy scipy pandas
cd 01_dataset/
python generate_rain.py
# Output goes to 01_dataset/raw/ (~15 seconds runtime)
```

---

## Module 02 — RNeNcodec training and inference

**Path:** `02_rnencodec/`

A GRU-based autoregressive model conditioned on the rain parameters. It predicts EnCodec's discrete RVQ tokens step-by-step and decodes them back to audio via the EnCodec decoder.

### Module structure

```
02_rnencodec/
├── rnencodec/                  # Installable Python package
│   ├── model/                  # GRU model definition and config
│   ├── audioDataLoader/        # Dataset loading utilities
│   ├── generator/              # RNNGenerator, real-time streaming helpers
│   └── utils/                  # IO, downloads, miscellaneous
├── dataprep/                   # Data preparation pipeline (steps 0–4)
├── training/                   # Training loop, checkpointing, TensorBoard
├── inference/                  # Offline and real-time (GUI) inference
├── quickstart/                 # Guided notebooks: dataset → train → inference
├── scripts/                    # ONNX export and sanity-check utilities
├── model/                      # Pretrained checkpoints and run config
│   ├── config_v2.json          # Full training configuration
│   ├── conditioning_config.json# Parameter metadata (names, ranges, units)
│   └── checkpoints/            # Saved weights (epoch 25, 50, 75, last)
└── data/                       # Processed dataset (normalized, tokens, HF format)
```

### Data preparation pipeline

Run these scripts in order after generating the raw dataset in `01_dataset/`:

| Step | Script | Description |
|------|--------|-------------|
| 0 | `dataprep/step_0_visualization.py` | Inspect raw audio and validate CSV alignment |
| 1 | `dataprep/step_1_normalization.py` | Normalize audio amplitude and parameter ranges to [0, 1] |
| 2 | `dataprep/step_2_encodec.py` | Encode audio to `.ecdc` discrete token files |
| 3 | `dataprep/step_3_sidecars.py` | Generate `.cond.npy` per-frame conditioning arrays |
| 4 | `dataprep/step_4_HF.py` | Package into Hugging Face `datasets` format |

### Model architecture

A 3-layer GRU with hidden size 128. The input projection splits the budget between the EnCodec latent embedding and the conditioning parameter embedding. Eight sequential decoder heads (one per RVQ level) each predict logits over the 1024-token codebook. Supports hard (sampling / argmax / Gumbel) and soft (softmax-weighted expected latent) cascade modes.

**Training configuration** (from `model/config_v2.json`):

| Hyperparameter | Value |
|---|---|
| Hidden size | 128 |
| GRU layers | 3 |
| Codebook levels (n_q) | 8 |
| Codebook size | 1024 |
| Cascade mode | hard |
| Sampling temperature | 0.8 |
| Top-k filtering | 8 |
| Dropout | 0.1 |
| Optimizer | Adam, lr = 5×10⁻³ |
| Epochs | 75 |
| Batch size | 100 |
| Teacher forcing schedule | [4, 4] epochs |
| Embedding noise (training) | Gaussian, weight = 0.05 |
| Per-codebook loss weights | [3.0, 2.0, 1.5, 1.0, 0.8, 0.6, 0.5, 0.4] |

### Installation

Requires Python >= 3.9, Conda (recommended), Linux or macOS.

```bash
cd 02_rnencodec/
conda env create -f environment.yml
conda activate rnencodec
python -m pip install -r requirements-conda.txt
python -m pip install -e .
python -m ipykernel install --user --name rnencodec --display-name "Python (rnencodec)"
```

For real-time audio output on Linux:

```bash
sudo apt-get install -y libportaudio2
```

For GPU training (optional, NVIDIA):

```bash
micromamba install -y pytorch=2.5.* torchaudio=2.5.* pytorch-cuda=12.4 -c pytorch -c nvidia -c conda-forge
```

### Quickstart

Three sequential notebooks in `02_rnencodec/quickstart/`:

```bash
cd 02_rnencodec/
jupyter lab quickstart/
```

| Notebook | Purpose |
|---|---|
| `1_dataset.ipynb` | Prepare the HF dataset from normalized audio and CSV pairs |
| `2_train.ipynb` | Run the full training loop |
| `3_inference.ipynb` | Generate audio from a pretrained checkpoint |

### ONNX export

Scripts in `02_rnencodec/scripts/` export the GRU step and EnCodec decoder to ONNX for deployment outside of Python:

```bash
cd 02_rnencodec/
python scripts/a_export_rnn_step.py
python scripts/c_export_encodec_decoder.py
python scripts/b_sanity_check.py    # verify GRU step output
python scripts/d_sanity_decoder.py  # verify decoder output
```

---

## Module 03 — EnCodec latent-space analysis

**Path:** `03_encodec/`

A standalone analysis of EnCodec's discrete and continuous latent representations on this dataset, independent of the GRU model. The main notebook is `EncoderExplorerCore.ipynb`. Figures are saved to `03_encodec/figures/`.

Analysis covers:

- Codebook utilization: vocabulary coverage and normalized Shannon entropy per RVQ level
- Rank-frequency distributions (Zipfian structure of token usage)
- PCA of the 128-dimensional continuous latent space
- Autocorrelation and power spectral density of detrended latent principal components, fitted against theoretical OU Lorentzian spectra
- Latent interpolation between parameter extremes

### Installation

```bash
cd 03_encodec/
conda env create -f environment.yml
conda activate encodec_explore
python -m ipykernel install --user --name encodec_explore --display-name "Encodec Explorer"
jupyter lab EncoderExplorerCore.ipynb
```

---

## Output samples

Four pre-generated audio examples are in `output_samples/`, exploring the corners of the parameter space:

| File | Description |
|------|-------------|
| `01_light_drizzle.wav` | Low rate, small drops — artifacts most audible here |
| `02_heavy_rain_small_drops.wav` | High rate, small drops |
| `03_mid_rain_large_drops.wav` | Mid rate, large drops |
| `04_extreme_storm.wav` | Maximum rate and diameter |

---

## Citation

If you use this work, please cite:

```bibtex
@article{puerto2026rnencodec,
  title       = {Neural Synthesis of Parametric Stochastic Textures: A Stress Test for RNeNcodec},
  author      = {Puerto, Germ\'{a}n},
  institution = {Universitat Pompeu Fabra},
  year        = {2026}
}
```

The RNeNcodec architecture this project builds on:

```bibtex
@misc{wyse2025rnencodec,
  title  = {RNeNcodec: Lightweight RNN over Encodec Tokens for Interactive Audio},
  author = {Wyse, Lonce},
  year   = {2025},
  url    = {https://github.com/lonce/RNeNcodec}
}
```

---

## License

See [`LICENSE`](LICENSE).
