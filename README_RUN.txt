Quick run instructions (within the zip):

1. Create virtual environment and install requirements:
   python -m venv venv
   source venv/bin/activate   # mac/linux
   venv\Scripts\activate    # windows (PowerShell)
   pip install -r requirements.txt

2. Preprocess (creates data/processed/train.csv and val.csv):
   python src/preprocess.py --data-dir data/Solar_Panel_Dataset --out-csv data/processed/meta.csv --val-split 0.2

3. Train a small model (runs quickly on CPU for demo):
   python src/train_classification.py --data-dir data/processed --epochs 3 --batch-size 16 --lr 1e-3 --img-size 128 --save-dir models

4. Run Streamlit app (for inference):
   streamlit run app.py

Note: This is a demo using synthetic images. Replace the images under data/Solar_Panel_Dataset/ with real images later for meaningful performance.
