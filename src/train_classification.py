import os, time
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
import timm
from sklearn.preprocessing import LabelEncoder
from src.dataset import SolarDataset
from tqdm import tqdm

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss=0
    for images, labels in tqdm(loader, desc='train'):
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()*images.size(0)
    return running_loss/len(loader.dataset)

def validate(model, loader, criterion, device):
    model.eval()
    total=0; correct=0; running_loss=0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()*images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds==labels).sum().item()
            total += labels.size(0)
    return running_loss/len(loader.dataset), correct/total

def build_model(num_classes, model_name='tf_efficientnet_b0', pretrained=True):
    m = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    return m

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True, help='directory with processed metadata CSVs')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--img-size', type=int, default=128)
    parser.add_argument('--save-dir', default='models')
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    train_df = pd.read_csv(os.path.join(args.data_dir,'train.csv'))
    val_df = pd.read_csv(os.path.join(args.data_dir,'val.csv'))

    le = LabelEncoder()
    train_df['label_idx'] = le.fit_transform(train_df['label'])
    val_df['label_idx'] = le.transform(val_df['label'])

    train_ds = SolarDataset(train_df, img_size=args.img_size, mode='train')
    val_ds = SolarDataset(val_df, img_size=args.img_size, mode='val')

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = build_model(num_classes=len(le.classes_), model_name='tf_efficientnet_b0').to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_acc=0.0
    for epoch in range(args.epochs):
        t0=time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        print(f"Epoch {epoch+1}/{args.epochs} - train_loss: {train_loss:.4f} val_loss: {val_loss:.4f} val_acc: {val_acc:.4f} time: {time.time()-t0:.1f}s")
        if val_acc>best_acc:
            best_acc=val_acc
            torch.save({'model_state': model.state_dict(), 'label_encoder': le.classes_.tolist()}, os.path.join(args.save_dir, 'best_classification.pth'))
            print('Saved best model')
