import torch
import torch.nn as nn
import torchvision.models as models
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
import os

class SkinLesionClassifier(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.backbone = models.resnet50(weights=None)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

class SkinPredictor:
    def __init__(self, model_path='best_model.pth'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = SkinLesionClassifier(num_classes=7)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        self.classes = {
            0: ('光化性角化病', '癌前病变', '⚠️ 建议就医，可考虑冷冻或局部治疗'),
            1: ('基底细胞癌', '恶性', '⚠️ 请立即就医，需要手术切除'),
            2: ('良性角化病', '良性', '✅ 良性，定期观察即可'),
            3: ('皮肤纤维瘤', '良性', '✅ 良性，无需特殊处理'),
            4: ('黑色素瘤', '恶性', '🚨 紧急！请立即到皮肤科就诊'),
            5: ('黑色素细胞痣', '良性', '✅ 良性，注意观察有无变化'),
            6: ('血管病变', '良性', '✅ 良性，一般无需处理')
        }
        
        self.transform = A.Compose([
            A.Resize(224, 224),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    
    def predict(self, image_path):
        image = Image.open(image_path).convert('RGB')
        image_np = np.array(image)
        processed = self.transform(image=image_np)['image']
        processed = processed.unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(processed)
            probs = torch.softmax(outputs, dim=1)
            pred_class = probs.argmax().item()
            confidence = probs[0, pred_class].item()
        
        disease_name, severity, advice = self.classes[pred_class]
        return {
            'disease': disease_name,
            'severity': severity,
            'confidence': confidence,
            'advice': advice,
            'pred_class': pred_class
        }