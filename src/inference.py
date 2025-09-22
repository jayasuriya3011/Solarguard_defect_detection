import torch, os
from PIL import Image, ImageDraw
import torchvision.transforms as T

def load_classification_model(path, device='cpu'):
    ckpt = torch.load(path, map_location=device)
    model = torch.hub.load('rwightman/pytorch-image-models','tf_efficientnet_b0', pretrained=False, num_classes=len(ckpt.get('label_encoder',[])))
    model.load_state_dict(ckpt['model_state'])
    model.to(device).eval()
    labels = ckpt.get('label_encoder',[])
    return model, labels

def predict_classification(model, img_pil, labels, device='cpu', img_size=128):
    transform = T.Compose([T.Resize((img_size,img_size)), T.ToTensor(), T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])])
    x = transform(img_pil).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    top_idx = int(probs.argmax())
    return labels[top_idx], float(probs[top_idx])
