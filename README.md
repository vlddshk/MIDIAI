# 🎵 MIDI AI: Transformer-Based Music Generation

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-FF7C00?style=flat&logo=gradio&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green.svg)

**MIDI AI** is an artificial intelligence project that uses a Transformer architecture to generate music in MIDI format. The model is trained on a dataset of MIDI files and is capable of creating new, unique musical compositions. The project includes a user-friendly web interface powered by Gradio to configure generation parameters (duration, creativity level, etc.).

---

## 🖥️User Interface

![](assets/midi_main_window.png)

---

## 📁 Project Structure

```text
MIDIAI/
├── data/
│   ├── raw_midi/               # Directory for downloaded MIDI files
│   └── tokens/                 # Cached tokenized data (numpy arrays)
├── models/
│   └── checkpoints/            # Saved weights of trained models (.pth)
├── src/
│   ├── config.py / .yaml       # Hyperparameter settings (batch size, learning rate, etc.)
│   ├── tokenizer.py            # Tokenization logic (MIDI <-> Tokens conversion)
│   ├── dataset.py              # PyTorch Dataset and DataLoader
│   ├── model.py                # Model architecture (MusicTransformer)
│   └── generate.py             # Music generation logic
├── train.py                    # Main script to start training
├── app.py                      # Web interface powered by Gradio
└── requirements.txt            # List of dependencies
```

## Setup and Execution

### 1. Clone the repository and setup the environment
Make sure you have Python 3.8 or newer installed.
```bash
git clone https://github.com/your-username/MIDIAI.git
cd MIDIAI
pip install -r requirements.txt
```
*(Main dependencies: `torch`, `gradio`, `miditok`, `tqdm`)*

### 2. Data Preparation
Create the `data/raw_midi/` directory (if it doesn't exist yet) and add your `.mid` or `.midi` files there for training:
```bash
mkdir -p data/raw_midi
# Copy your MIDI files to data/raw_midi/
```

### 3. Model Training
Run the training script. The model will automatically tokenize the MIDI files and start training, saving checkpoints in the `models/checkpoints/` folder.
```bash
python train.py
```
*Automatic use of CUDA (GPU) is supported, if available, to speed up the process.*

### 4. Music Generation (Web Interface)
Once the model is trained (or if you have ready checkpoints), launch the UI for generation:
```bash
python app.py
```
Go to the local link that appears in the terminal.

## Configuration Options (via UI)
- **Model Checkpoint**: The ability to choose the best checkpoint from pre-trained ones.
- **Duration**: Set the desired track duration in seconds.
- **Creativity (Temperature)**: The higher the value (e.g., > 1.0), the more unpredictable and creative the generation will be. Lower values yield more stable and repetitive results.
- **Note Filter (Top-K)**: Limits the number of the most likely notes the model considers at each step to avoid false or dissonant sounds.

## Architecture
- **Tokenizer**: Converts MIDI events (Note On, Note Off, Time Shift, Velocity) into a sequence of integers (tokens).
- **Model**: `MusicTransformer` is based on the Attention mechanism. It allows the model to understand long-term dependencies in music, such as rhythm, chords, and structure.
- **Generation**: Uses an autoregressive approach (token-by-token generation) utilizing `top-k` sampling and `temperature`.
