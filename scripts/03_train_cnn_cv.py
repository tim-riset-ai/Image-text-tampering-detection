import os
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZE, EPOCHS, BATCH, FOLDS, SEED = 320, 15, 16, 5, 42
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tf_train = transforms.Compose([transforms.Resize((SIZE, SIZE)), transforms.RandomHorizontalFlip(),
                               transforms.ToTensor(), norm])
tf_eval = transforms.Compose([transforms.Resize((SIZE, SIZE)), transforms.ToTensor(), norm])


class ElaSet(Dataset):
    def __init__(self, df, tf): self.df, self.tf = df.reset_index(drop=True), tf
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        return self.tf(Image.open(os.path.join(ROOT, r["ela"])).convert("RGB")), float(r["label"])


def build():
    m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    for p in m.features.parameters(): p.requires_grad = False
    for p in m.features[-3:].parameters(): p.requires_grad = True
    m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 1))
    return m.to(dev)


def train(df):
    torch.manual_seed(SEED)
    m = build()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-3)
    dl = DataLoader(ElaSet(df, tf_train), batch_size=BATCH, shuffle=True)
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(EPOCHS):
        m.train(); tot = 0
        for x, y in dl:
            x, y = x.to(dev), y.float().to(dev)
            opt.zero_grad(); loss = lossf(m(x).squeeze(1), y); loss.backward(); opt.step()
            tot += loss.item() * len(x)
        print(f"  epoch {ep+1}/{EPOCHS} loss={tot/len(df):.4f}")
    return m


@torch.no_grad()
def predict(m, df):
    m.eval(); out = []
    for x, _ in DataLoader(ElaSet(df, tf_eval), batch_size=BATCH):
        out += torch.sigmoid(m(x.to(dev)).squeeze(1)).cpu().tolist()
    return np.array(out)


def main():
    df = pd.read_csv(os.path.join(ROOT, "data", "labels.csv"))
    df["cnn_prob"] = np.nan
    for k, (tr, te) in enumerate(GroupKFold(FOLDS).split(df, df["label"], df["group"])):
        print(f"Fold {k+1}/{FOLDS}: train={len(tr)} test={len(te)}")
        m = train(df.iloc[tr])
        df.loc[df.index[te], "cnn_prob"] = predict(m, df.iloc[te])
    os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
    df[["name", "label", "group", "cnn_prob"]].to_csv(os.path.join(ROOT, "outputs", "oof_cnn.csv"), index=False)
    print("Melatih model final pada semua data...")
    torch.save(train(df).state_dict(), os.path.join(ROOT, "outputs", "cnn_final.pt"))
    print("Selesai.")


if __name__ == "__main__":
    main()