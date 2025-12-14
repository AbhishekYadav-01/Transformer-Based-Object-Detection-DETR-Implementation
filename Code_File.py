# -*- coding: utf-8 -*-
import tarfile

tar = tarfile.open('VOCtrainval_06-Nov-2007.tar', 'r')

tar.extractall()

tar.close()

import os
import xml.etree.ElementTree as ET
import time
from collections import defaultdict
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
from scipy.optimize import linear_sum_assignment

###############################
# Step 1: Data Loading and Splitting
###############################

class VOCDataset(Dataset):
    def __init__(self, root_dir, image_set='trainval', transforms=None, target_size=(256, 256), max_samples=None):
        self.root_dir = root_dir
        self.image_set = image_set
        self.transforms = transforms
        self.target_size = target_size

        image_set_path = os.path.join(root_dir, 'ImageSets', 'Main', f'{image_set}.txt')
        with open(image_set_path, 'r') as f:
            all_ids = [line.strip() for line in f.readlines()]
            if max_samples:
                all_ids = all_ids[:max_samples]
            self.ids = all_ids

        self.img_dir = os.path.join(root_dir, 'JPEGImages')
        self.ann_dir = os.path.join(root_dir, 'Annotations')
        self.classes = [
            "__background__", "aeroplane", "bicycle", "bird", "boat", "bottle",
            "bus", "car", "cat", "chair", "cow", "diningtable", "dog", "horse",
            "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"
        ]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        img = Image.open(os.path.join(self.img_dir, img_id + ".jpg")).convert("RGB")
        orig_w, orig_h = img.size
        img = img.resize(self.target_size)
        target_w, target_h = self.target_size

        tree = ET.parse(os.path.join(self.ann_dir, img_id + ".xml"))
        root = tree.getroot()
        boxes, labels = [], []
        for obj in root.findall("object"):
            label = self.classes.index(obj.find("name").text)
            bbox = obj.find("bndbox")
            xmin = float(bbox.find("xmin").text) * (target_w / orig_w)
            ymin = float(bbox.find("ymin").text) * (target_h / orig_h)
            xmax = float(bbox.find("xmax").text) * (target_w / orig_w)
            ymax = float(bbox.find("ymax").text) * (target_h / orig_h)
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(label)

        boxes = torch.tensor(boxes, dtype=torch.float32) / torch.tensor([target_w, target_h, target_w, target_h])
        labels = torch.tensor(labels, dtype=torch.long)
        target = {"boxes": boxes, "labels": labels, "image_id": torch.tensor([idx])}

        if self.transforms:
            img = self.transforms(img)
        return img, target

###############################
# Step 2: Model Implementation
###############################

class PositionalEncoding2D(nn.Module):
    def __init__(self, d_model, height, width):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, d_model, height, width) * 0.02)

    def forward(self, x):
        return x + self.pos_embed

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        layers = []
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            out_dim = output_dim if i == num_layers - 1 else hidden_dim
            layers.append(nn.Linear(in_dim, out_dim))
            if i < num_layers - 1:
                layers.append(nn.ReLU())
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)

class DETRResNet50(nn.Module):
    def __init__(self, num_classes, num_queries=50, hidden_dim=256):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        self.conv = nn.Conv2d(2048, hidden_dim, 1)
        self.pos_encoder = PositionalEncoding2D(hidden_dim, 8, 8)

        self.transformer = nn.Transformer(
            d_model=hidden_dim,
            nhead=8,
            num_encoder_layers=6,
            num_decoder_layers=6
        )
        self.query_pos = nn.Parameter(torch.rand(num_queries, hidden_dim))
        self.class_embed = nn.Linear(hidden_dim, num_classes + 1)
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)

    def forward(self, x):
        B = x.shape[0]
        feat = self.backbone(x)
        feat = self.conv(feat)
        feat = self.pos_encoder(feat)
        feat = feat.flatten(2).permute(2, 0, 1)

        query_pos = self.query_pos.unsqueeze(1).repeat(1, B, 1)
        hs = self.transformer(feat, query_pos)
        hs = hs.permute(1, 0, 2)

        return {
            "pred_logits": self.class_embed(hs),
            "pred_boxes": self.bbox_embed(hs).sigmoid()
        }

###############################
# Step 3: Training Utilities
###############################

def hungarian_matching(outputs, targets):
    indices = []
    pred_logits = outputs['pred_logits']
    pred_boxes = outputs['pred_boxes']
    B, num_queries, _ = pred_logits.shape

    for i in range(B):
        tgt_labels = targets[i]['labels']
        tgt_boxes = targets[i]['boxes']
        out_prob = pred_logits[i].softmax(-1)
        cost_class = -out_prob[:, tgt_labels]
        cost_bbox = torch.cdist(pred_boxes[i], tgt_boxes, p=1)
        C = cost_class + cost_bbox
        C = C.detach().cpu().numpy()
        row_ind, col_ind = linear_sum_assignment(C)
        indices.append((torch.as_tensor(row_ind), torch.as_tensor(col_ind)))

    return indices

def compute_loss(outputs, targets, indices, num_classes, lambda_bbox=5.0):
    pred_logits = outputs['pred_logits']
    pred_boxes = outputs['pred_boxes']
    B, num_queries, _ = pred_logits.shape
    device = pred_logits.device

    target_classes = torch.full((B, num_queries), num_classes, dtype=torch.long, device=device)
    target_boxes = torch.zeros((B, num_queries, 4), dtype=torch.float32, device=device)

    for i, (row_ind, col_ind) in enumerate(indices):
        target_classes[i, row_ind] = targets[i]['labels'][col_ind]
        target_boxes[i, row_ind] = targets[i]['boxes'][col_ind]

    loss_class = F.cross_entropy(pred_logits.reshape(-1, num_classes+1),
                                target_classes.reshape(-1), reduction='sum')
    num_objs = sum(len(t['labels']) for t in targets)
    loss_class = loss_class / (num_objs + 1e-6)

    loss_bbox = F.l1_loss(pred_boxes, target_boxes, reduction='none').sum() / (num_objs + 1e-6)

    return loss_class + lambda_bbox * loss_bbox

###############################
# Step 4: Training and Evaluation
###############################

def train_model(model, train_loader, test_loader, num_epochs, device, num_classes):
    print(f"Initializing DETR model with ResNet-50 backbone...")
    print(f"Training on {len(train_loader.dataset)} samples, validating on {len(test_loader.dataset)} samples")
    print(f"Using device: {device}\n")

    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        start_time = time.time()

        for imgs, targets in train_loader:
            imgs = torch.stack(imgs).to(device)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            outputs = model(imgs)
            indices = hungarian_matching(outputs, targets)
            loss = compute_loss(outputs, targets, indices, num_classes)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        epoch_time = time.time() - start_time
        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{num_epochs} | Loss: {avg_loss:.4f} | Time: {int(epoch_time//60)}m {int(epoch_time%60)}s")

        if (epoch+1) % 5 == 0 or (epoch+1) == num_epochs:
            evaluate_model(model, test_loader, device, num_classes)

    print(f"\nTraining completed in {num_epochs} epochs")
    torch.save(model.state_dict(), "detr_resnet50_voc2007.pth")
    print("Final model saved to: detr_resnet50_voc2007.pth")

def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    return iou

def evaluate_model(model, dataloader, device, num_classes, iou_thresholds=[0.5, 0.75], conf_thresh=0.1):
    model.eval()
    stats = defaultdict(lambda: {'tp':0, 'fp':0, 'fn':0})
    class_stats = defaultdict(lambda: {'tp':0, 'fp':0, 'fn':0})

    print("\nStarting evaluation on test set...")
    with torch.no_grad():
        for imgs, targets in tqdm(dataloader, desc="Processing batches", unit="batch"):
            imgs = torch.stack(imgs).to(device)
            outputs = model(imgs)
            pred_logits = outputs['pred_logits'].softmax(-1)
            pred_boxes = outputs['pred_boxes']

            for i in range(len(imgs)):
                scores, labels = pred_logits[i].max(-1)
                keep = scores > conf_thresh
                pred_boxes_i = pred_boxes[i][keep]
                pred_labels_i = labels[keep]
                pred_scores_i = scores[keep]

                gt_boxes = targets[i]['boxes'].cpu().numpy()
                gt_labels = targets[i]['labels'].cpu().numpy()

                for thr in iou_thresholds:
                    matched = set()
                    for pb, pl, ps in zip(pred_boxes_i, pred_labels_i, pred_scores_i):
                        best_iou = 0.0
                        best_idx = -1
                        for j, (gb, gl) in enumerate(zip(gt_boxes, gt_labels)):
                            if pl != gl:
                                continue
                            iou = compute_iou(pb.cpu().numpy(), gb)
                            if iou > best_iou:
                                best_iou = iou
                                best_idx = j

                        if best_iou >= thr:
                            if best_idx not in matched:
                                stats[thr]['tp'] += 1
                                class_stats[(thr, pl.item())]['tp'] += 1
                                matched.add(best_idx)
                            else:
                                stats[thr]['fp'] += 1
                                class_stats[(thr, pl.item())]['fp'] += 1
                        else:
                            stats[thr]['fp'] += 1
                            class_stats[(thr, pl.item())]['fp'] += 1

                    stats[thr]['fn'] += len(gt_boxes) - len(matched)
                    for gl in gt_labels:
                        if gl not in [x[1] for x in matched]:
                            class_stats[(thr, gl)]['fn'] += 1

    print("\nEvaluation Results:")
    print("=================================")

    # Calculate overall metrics
    results = {}
    for thr in iou_thresholds:
        tp = stats[thr]['tp']
        fp = stats[thr]['fp']
        fn = stats[thr]['fn']

        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-6)

        results[thr] = {
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

        print(f"Average Precision @ IoU={thr:.2f} (AP{int(thr*100)}):")
        print(f"- Precision: {precision:.4f}")
        print(f"- Recall: {recall:.4f}")
        print(f"- F1 Score: {f1:.4f}\n")

    # Calculate class-wise metrics
    class_results = defaultdict(dict)
    for (thr, class_id), counts in class_stats.items():
        if class_id == 0:  # Skip background
            continue

        tp = counts['tp']
        fp = counts['fp']
        fn = counts['fn']

        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-6)

        class_results[thr][class_id] = {
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

    # Get top 5 classes by AP50
    ap50_classes = []
    for class_id in range(1, num_classes+1):
        if (0.5, class_id) in class_stats:
            tp = class_stats[(0.5, class_id)]['tp']
            fp = class_stats[(0.5, class_id)]['fp']
            fn = class_stats[(0.5, class_id)]['fn']
            precision = tp / (tp + fp + 1e-6)
            recall = tp / (tp + fn + 1e-6)
            ap50 = (precision + recall) / 2  # Simplified AP
            ap50_classes.append((class_id, ap50))

    ap50_classes.sort(key=lambda x: x[1], reverse=True)

    print("Class-wise Performance (Top 5):")
    for i, (class_id, ap) in enumerate(ap50_classes[:5]):
        class_name = train_loader.dataset.dataset.classes[class_id]
        print(f"{i+1}. {class_name}: AP50={ap:.4f}")

    return results, class_results

###############################
# Main Execution
###############################

if __name__ == "__main__":
    # Configuration
    root_dir = "VOCdevkit/VOC2007"
    max_samples = 1000
    target_size = (256, 256)
    num_classes = 20
    num_epochs = 10
    batch_size = 4

    # Data loading
    full_dataset = VOCDataset(
        root_dir, image_set='trainval',
        transforms=T.Compose([
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        target_size=target_size,
        max_samples=max_samples
    )

    train_size = int(0.8 * max_samples)
    test_size = max_samples - train_size
    train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size])

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=lambda x: tuple(zip(*x))
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size,
        collate_fn=lambda x: tuple(zip(*x))
    )

    # Model and training
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DETRResNet50(num_classes=num_classes)

    train_model(
        model, train_loader, test_loader,
        num_epochs=num_epochs,
        device=device,
        num_classes=num_classes
    )
