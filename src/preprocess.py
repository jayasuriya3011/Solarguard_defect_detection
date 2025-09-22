import argparse, os, pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

def build_csv(data_dir, out_csv, val_split=0.2):
    classes = [d.name for d in Path(data_dir).iterdir() if d.is_dir()]
    records = []
    for cls in classes:
        folder = Path(data_dir)/cls
        for p in folder.iterdir():
            if p.suffix.lower() in ['.jpg','.png','.jpeg','.bmp']:
                records.append({'image': str(p.resolve()), 'label': cls})
    df = pd.DataFrame(records)
    train, val = train_test_split(df, test_size=val_split, stratify=df['label'], random_state=42)
    os.makedirs(Path(out_csv).parent, exist_ok=True)
    train.to_csv(Path(out_csv).with_name('train.csv'), index=False)
    val.to_csv(Path(out_csv).with_name('val.csv'), index=False)
    df.to_csv(out_csv, index=False)
    print(f"Wrote {len(df)} rows. Train: {len(train)} Val: {len(val)}")

if __name__ == '__main__':
    import argparse, os
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--out-csv', default='data/processed/meta.csv')
    parser.add_argument('--val-split', type=float, default=0.2)
    args = parser.parse_args()
    build_csv(args.data_dir, args.out_csv, args.val_split)
