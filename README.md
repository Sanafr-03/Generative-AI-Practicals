# Generative AI Practicals

A collection of 10 Generative AI Lab practical programs, organized into individual folders. The practical titles and program objectives follow the submitted VII Semester practical report.

## Practical Index

| No. | Practical | Folder |
|---:|---|---|
| 1 | Practice of UNIX Basic and Advanced Commands | [`01-unix-basic-advanced-commands/`](01-unix-basic-advanced-commands/) |
| 2 | Building a Simple Neural Network using Python (TensorFlow/Keras) | [`02-simple-neural-network-keras/`](02-simple-neural-network-keras/) |
| 3 | Implement Backpropagation Algorithm | [`03-backpropagation-algorithm/`](03-backpropagation-algorithm/) |
| 4 | Building GAN for Image Generation | [`04-gan-image-generation/`](04-gan-image-generation/) |
| 5 | Implementing Transformer-based Text Generation | [`05-transformer-text-generation/`](05-transformer-text-generation/) |
| 6 | LSTM-based Sequential Data Prediction | [`06-lstm-sequential-prediction/`](06-lstm-sequential-prediction/) |
| 7 | Data Preprocessing using Python (Missing values, Normalization, Encoding) | [`07-data-preprocessing/`](07-data-preprocessing/) |
| 8 | Generating Art or Music using Pre-trained Generative Models | [`08-neural-style-transfer/`](08-neural-style-transfer/) |
| 9 | Developing Healthcare or Finance Application using Generative AI | [`09-medisynth-healthcare-application/`](09-medisynth-healthcare-application/) |
| 10 | Case Study and Deployment: Challenges in Real-world Generative AI | [`10-case-study-deployment/`](10-case-study-deployment/) |

## Requirements

- Python 3.10+ (Python 3.11 is a good general choice)
- Linux/Ubuntu or WSL for Practical 1
- Install dependencies from `requirements.txt` for Python practicals.

## Setup

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Run each Python practical from its own folder, for example:

```bash
cd 03-backpropagation-algorithm
python practical_03.py
```

Practical 1 is a Bash script and should be run in Linux/Ubuntu/WSL:

```bash
cd 01-unix-basic-advanced-commands
bash practical_01.sh
```

## Notes

- Practical 4 downloads MNIST on its first run.
- Practical 8 uses the pretrained ImageNet VGG19 weights; torchvision downloads them on first run. It creates demo input images if none are present in its `assets/` folder.
- Some training practicals may take several minutes and are best run on a machine with sufficient RAM.
- Output folders are created by the scripts when needed.

## Author

Sana Fatima Rahman  
Generative AI Lab | VII Semester 2026–27  
Institute for Technology and Management, Raipur
