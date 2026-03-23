# ML Task 6 - Iris Neural Network Classifier

This project trains a feed-forward neural network on the Iris dataset using TensorFlow/Keras.
The script reads the dataset from a zip file, trains the model, evaluates it, and saves training artifacts.

## Project Files

- `task3_neural_network.py`: Main training and evaluation script.
- `task3_outputs/`: Generated outputs such as metrics, model architecture, trained model, and plots.
- `Data Set For Task-20260306T061053Z-3-001.zip`: Input dataset archive used by the script.

## Requirements

- Python 3.9+ (recommended)
- Packages:
  - tensorflow
  - numpy
  - matplotlib

## Setup

1. Create and activate virtual environment:

   Windows PowerShell:
   - `python -m venv .venv`
   - `.\.venv\Scripts\Activate.ps1`

2. Install dependencies:
   - `pip install tensorflow numpy matplotlib`

## Run

From the project root:

- `python task3_neural_network.py`

## Expected Outputs

After running, files are saved in `task3_outputs/`:

- `final_metrics.json`
- `final_metrics.txt`
- `model_architecture.json`
- `model_architecture.txt`
- `iris_classifier.keras`
- `training_curves.png`

## Notes

- The script expects the zip file to be present in the project root with this exact name:
  - `Data Set For Task-20260306T061053Z-3-001.zip`
- If the zip file is missing, the script will raise a `FileNotFoundError`.

## GitHub

If you are uploading this project to GitHub:

- Keep `.venv/` excluded via `.gitignore`.
- Keep large dataset archives (`*.zip`) excluded unless your instructor specifically requires them in the repository.
