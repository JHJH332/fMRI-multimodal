import pickle
import numpy as np
import torch
from torch.utils.data import Dataset


def normalize(arr: np.ndarray):
    arr = arr.astype(np.float32)
    mean = arr.mean()
    std = arr.std()
    if std == 0:
        return arr - mean
    return (arr - mean) / std


def safe_tensor(x, normalize_flag=False, dtype=torch.float32):
    arr = np.array(x)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if normalize_flag:
        arr = normalize(arr)
    return torch.tensor(arr, dtype=dtype)


def load_emotion_embeddings(pkl_path: str, emb_dim: int = 100):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    v0 = v1 = v2 = None
    for item in data:
        if "valence_label" not in item or "valence_embedding" not in item:
            continue
        y = int(item["valence_label"])
        if y == 0 and v0 is None:
            v0 = item["valence_embedding"]
        elif y == 1 and v1 is None:
            v1 = item["valence_embedding"]
        elif y == 2 and v2 is None:
            v2 = item["valence_embedding"]

        if all(v is not None for v in [v0, v1, v2]):
            break

    if v0 is None:
        v0 = np.zeros(emb_dim, dtype="float32")
    if v1 is None:
        v1 = np.zeros(emb_dim, dtype="float32")
    if v2 is None:
        v2 = np.zeros(emb_dim, dtype="float32")

    return np.stack([v0, v1, v2], axis=0).astype("float32")


class MOSEIDataset(Dataset):
    def __init__(self, raw_list):
        self.data = raw_list

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def collate_fn(batch):
    text_list, audio_list, image_list, fmri_list, labels = [], [], [], [], []

    for item in batch:
        text_list.append(safe_tensor(item["text_feature"], normalize_flag=True))
        audio_list.append(safe_tensor(item["audio"], normalize_flag=True))
        image_list.append(safe_tensor(item["video"], normalize_flag=True))

        fmri = safe_tensor(item["brain"], normalize_flag=False)
        if fmri.ndim == 1:
            fmri = fmri.unsqueeze(0)
        fmri_list.append(fmri)

        labels.append(int(item["valence_label"]))

    return {
        "text": torch.nn.utils.rnn.pad_sequence(text_list, batch_first=True),
        "audio": torch.nn.utils.rnn.pad_sequence(audio_list, batch_first=True),
        "image": torch.nn.utils.rnn.pad_sequence(image_list, batch_first=True),
        "fmri": torch.nn.utils.rnn.pad_sequence(fmri_list, batch_first=True),
        "label": torch.tensor(labels, dtype=torch.long),
    }
