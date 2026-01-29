# Biometric Palmprint Cryptosystem

A secure palmprint authentication system that combines deep learning with cryptographic template protection. Built as part of my undergraduate thesis on biometric security and privacy.

## What it does

This system uses MobileNetV2 neural networks to extract unique features from palmprint images, then protects those features using AES-256 encryption. The goal is to create a biometric authentication system that's both accurate and secure against template theft.

**Key results:**
- 90.94% authentication accuracy
- 9.95% equal error rate
- 96.35% ROC AUC
- Cryptographically secure templates (irreversible, revocable, unlinkable)

## How it works

The system processes palmprint images through several stages:

1. **Preprocessing** - Applies CLAHE (contrast enhancement) and resizes images to 160×160 pixels
2. **Feature extraction** - Uses a MobileNetV2 CNN with attention layers to create 128-dimensional embeddings
3. **Key generation** - Converts embeddings into cryptographic keys using SHA-256
4. **Encryption** - Protects templates with AES-256-CBC encryption
5. **Authentication** - Compares encrypted templates while maintaining security guarantees

## Getting started

**Requirements:**
- Python 3.11 or 3.12
- TensorFlow 2.16+
- Standard ML libraries (OpenCV, NumPy, scikit-learn)

Install dependencies:
```bash
pip install -r requirements.txt
```

**Quick demo:**

If you want to see the evaluation report without running the full pipeline:
```bash
python generate_report.py
```

Then open `results/report/report.html` in your browser.

**Full pipeline:**

If you have the palmprint dataset:
```bash
# 1. Split the data
python data_splitting.py

# 2. Preprocess images
python preprocess_dataset.py

# 3. Train the model (takes 30-60 minutes on GPU)
python feature_extraction.py

# 4. Evaluate performance
python cryptographic_performance.py

# 5. Generate report
python generate_report.py
```

## Project structure
```
├── data_splitting.py              # Dataset preparation
├── preprocess_dataset.py          # Image preprocessing
├── feature_extraction.py          # Model training
├── cryptographic_performance.py   # Security evaluation
├── generate_report.py             # Report generation
├── requirements.txt               
├── models/                        # Trained models
├── results/                       # Evaluation outputs
└── preprocessed_dataset/          # Processed images
```

## Dataset

This project uses the Sapienza University Mobile Palmprint Database (SMPD). The dataset isn't included in this repository - you'll need to obtain it separately and place it in a `dataset/` folder.

## Technical details

**Model architecture:**
- MobileNetV2 backbone (pre-trained on ImageNet)
- Channel-wise attention mechanism
- Triplet loss training with hard negative mining
- 128-dimensional L2-normalized embeddings

**Security implementation:**
- SHA-256 for key derivation from biometric features
- AES-256-CBC encryption with random initialization vectors
- HMAC-SHA256 for template integrity verification
- Achieves irreversibility (98.70%), revocability (99.66%), and unlinkability

**Performance metrics:**
- Tested brute-force resistance: 3.67×10⁶⁰ years
- False acceptance rate and false rejection rate optimized for real-world use
- Comprehensive ROC analysis included in evaluation

## What I learned

This project taught me how to:
- Implement deep learning models for biometric authentication
- Integrate cryptographic primitives with ML systems
- Balance security requirements with usability
- Design reproducible ML pipelines
- Evaluate biometric systems using standard security metrics

## Notes

- Large files (datasets, trained models) are excluded via `.gitignore`
- GPU recommended for training, but not required
- Preprocessing and training can take significant time depending on dataset size
- The system is designed for research and educational purposes

## License

MIT License - see LICENSE file

## Acknowledgments

Dataset: Sapienza University Mobile Palmprint Database (SMPD)

---

**About me:** This was my undergraduate thesis project in Software Engineering, completed in 2025. If you have questions or feedback, feel free to reach out!

jvmirabbos@gmail.com