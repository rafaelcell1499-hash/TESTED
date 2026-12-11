# RVC Trainer (CPU-first) for AMD RX 6650 XT + Intel i5-12th Gen, Windows 11

A small GUI that wraps the stock [RVC WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) training scripts:
preprocess → pitch extraction → feature extraction → training.

## Important: read this first

**CPU training is the recommended path on your hardware.** Stock RVC training has no working DirectML path, and `torch-directml` pins old PyTorch versions that conflict with RVC's dependencies. The RX 6650 XT is also not a practical ROCm target on Windows.
If you pick "DirectML (AMD)", the app checks your setup and, as required, falls back to CPU with this message:

> GPU training is not stable on your current setup. Switching to CPU mode for reliability. Training will be slower but will complete successfully.

What is **not** implemented: GPU/ONNX-DML acceleration of feature extraction. All steps run on CPU, because that is what stock RVC supports reliably.

## Install

1. Install **Python 3.10**, **Git**, and **ffmpeg** (add ffmpeg to PATH: `ffmpeg -version` must work in a new terminal).
2. Set up RVC in its own virtual environment:
   ```powershell
   git clone https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI RVC
   cd RVC
   py -3.10 -m venv venv
   venv\Scripts\activate
   pip install torch torchvision torchaudio
   pip install -r requirements.txt
   ```
   Use the plain/CPU requirements. **Do not** use the CUDA/NVIDIA file.
3. Download the required models (HuBERT, RMVPE, pretrained v2 `f0G/f0D` for your sample rate) into `RVC/assets/` using RVC's download tool or the links in its README. Expected files:
   - `assets/hubert/hubert_base.pt`
   - `assets/rmvpe/rmvpe.pt`
   - `assets/pretrained_v2/f0G40k.pth`, `f0D40k.pth` (or 32k/48k)
4. Install this app (same venv is fine):
   ```powershell
   pip install -r requirements.txt
   python main.py
   ```
5. On the **Setup** tab, set the RVC folder and the Python executable (`RVC\venv\Scripts\python.exe`).

### Optional DirectML (experimental)
Only try this in a **separate** venv: `pip install -r requirements-dml.txt` (from RVC). If anything conflicts, delete that venv and stay on CPU.

## Usage

| Tab | What to do |
|---|---|
| Setup | Set RVC folder/Python, view detected CPU/GPU and suggested threads |
| Dataset | Pick audio folder, model name, sample rate, slice length, preprocessing threads |
| Training | Device (CPU recommended), batch size 4–8, epochs 200–500, save interval, training threads |
| Monitor | Live loss graph, epoch progress, colour-highlighted log with plain-language hints |
| Models | Lists `.pth` / `.index` files, opens folders, launches the RVC WebUI for inference |

**Threads on the i5-12th Gen:** the app suggests up to 12. If your PC feels sluggish while training, drop by 2 to leave room for Windows.

**Pre-flight check** (on Start): dataset exists and has audio, HuBERT/RMVPE/pretrained files present, `ffmpeg` on PATH, valid numbers.

## Known limitations

- Slice overlap is hard-coded in RVC's slicer; only slice length is exposed.
- The `.index` (retrieval) file is not built by this app. Build it in the RVC WebUI ("Train feature index") after training.
- Script arguments follow the current RVC WebUI layout; forks (e.g. rvc-next) may differ slightly.
- Not tested on real hardware by the author of this code. Run a short test (small dataset, 2 epochs) first.

## Compilar el .exe con GitHub Actions (ES)

1. Crea un repositorio en GitHub y sube TODO el contenido de esta carpeta (incluida `.github/`).
2. Ve a la pestaña **Actions** → "Build Windows EXE" → **Run workflow** (o simplemente haz push a `main`).
3. Al terminar (~3-5 min), descarga `RVCTrainer-windows` desde *Artifacts*.
4. Para publicar una versión: `git tag v1.0.0 && git push --tags` y el `.exe` aparece en *Releases*.

**Importante:** el `.exe` solo contiene esta interfaz. RVC y su Python 3.10 se instalan aparte (ver arriba); en la pestaña **Setup** indica la carpeta de RVC y su `python.exe`.
