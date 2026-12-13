"""
Shared code for Lesson 6 (Transformers on MAESTRO).

Used by both
  * notebooks/06-transformers.ipynb                (students: small model + pretrained comparison)
  * notebooks/06-transformers-pretraining-colab.ipynb  (teachers: train the large checkpoints on a GPU)

so that both work with the same data, checkpoints and plots.

Contents
  - data:        download / tokenize MAESTRO, MaestroDataset
  - checkpoints: save, export (strip optimizer), load, load_pretrained (download)
  - generation:  sampling with temperature / top-k, tokens -> MIDI -> audio
  - plotting:    learning curves, piano rolls, loss by position, attention maps

The models (Transformer, LSTM) and the training loops are written out in the notebooks
themselves; this file only contains the supporting code around them.

Tokenization uses the event representation of Music Transformer (Huang et al., 2018)
via `resources/_code/third_party/processor.py` (jason9693/midi-neural-processor, MIT licence):
    0..127    NOTE_ON  (pitch)
    128..255  NOTE_OFF (pitch)
    256..355  TIME_SHIFT (10 ms .. 1 s)
    356..387  VELOCITY (32 bins)
    388       PAD (only used for padding, never produced by the tokenizer)
"""

import math
import os
import pickle
import random
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

N_EVENTS = 388
PAD_TOKEN = 388
VOCAB_SIZE = N_EVENTS + 1

MAESTRO_MIDI_URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip"

# All datasets live in notebooks/resources/_datasets/:
#   maestro-v3.0.0/   the downloaded MIDI files
#   maestro_tokens/   the tokenized performances (train/val/test)
DATASETS_DIR = Path(__file__).resolve().parents[1] / "_datasets"
MAESTRO_DIR = DATASETS_DIR / "maestro-v3.0.0"
TOKENS_DIR = DATASETS_DIR / "maestro_tokens"
MAESTRO_SPLIT_SIZES = {"train": 962, "val": 137, "test": 177}  # number of performances per split (MAESTRO v3)

# Where the pretrained checkpoints live: notebooks/resources/_checkpoints/<model>/best_model.pt
# `load_pretrained` first looks for the file there and otherwise downloads it from `url`.
# The urls (tubCloud links) are set in section 4 of the Colab notebook, the files are too large for git.
# Only the small history.json files (learning curves of all epochs) are in the repository.
CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "_checkpoints"
PRETRAINED = {
    "transformer": dict(path="big_transformer/best_model.pt", url=None),
    "lstm":        dict(path="big_lstm/best_model.pt",        url=None),
}


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------

def _processor():
    # Imported lazily so the models can be used without pretty_midi installed
    from .third_party import processor
    return processor


def download_maestro_midi(root=DATASETS_DIR):
    """Download and extract the MIDI part of MAESTRO v3 (~57 MB zip, ~85 MB extracted) into root/maestro-v3.0.0."""
    root = Path(root)
    maestro_root = root / "maestro-v3.0.0"
    if (maestro_root / "maestro-v3.0.0.json").exists():
        print(f"MAESTRO already available at {maestro_root}")
        return maestro_root
    root.mkdir(parents=True, exist_ok=True)
    zip_path = root / "maestro-v3.0.0-midi.zip"
    if not zip_path.exists():
        print(f"Downloading {MAESTRO_MIDI_URL} ...")
        urllib.request.urlretrieve(MAESTRO_MIDI_URL, zip_path)
    print("Extracting ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(root)
    return maestro_root


def _encode_one(args):
    midi_path, out_path = args
    if not Path(out_path).exists():
        tokens = _processor().encode_midi(str(midi_path))
        with open(out_path, "wb") as f:
            pickle.dump(tokens, f)
    return out_path


def tokenize_maestro(maestro_root=MAESTRO_DIR, out_dir=TOKENS_DIR, splits=("train", "val", "test"), workers=None):
    """
    Convert MAESTRO MIDI files into lists of event tokens and store them as
    out_dir/{train,val,test}/<name>.pickle (using the official MAESTRO split).
    `splits` selects which splits to tokenize (e.g. ("val", "test") is ~4x faster than all).
    Already tokenized files are skipped, so this can be re-run safely.
    """
    import json
    from multiprocessing import Pool

    maestro_root, out_dir = Path(maestro_root), Path(out_dir)
    with open(maestro_root / "maestro-v3.0.0.json") as f:
        meta = json.load(f)
    # The json is column-oriented: {"split": {"0": "train", ...}, "midi_filename": {...}, ...}
    keys = list(meta["midi_filename"].keys())
    jobs = []
    for k in keys:
        split = meta["split"][k]
        split = "val" if split == "validation" else split
        if split not in splits:
            continue
        (out_dir / split).mkdir(parents=True, exist_ok=True)
        midi = maestro_root / meta["midi_filename"][k]
        jobs.append((midi, out_dir / split / (midi.name + ".pickle")))

    jobs = [(m, o) for m, o in jobs if not Path(o).exists()]
    if not jobs:
        print(f"All pieces of {list(splits)} are already tokenized.")
        return out_dir
    print(f"Tokenizing {len(jobs)} pieces of {list(splits)} ...")
    t0 = time.time()
    with Pool(workers or os.cpu_count()) as pool:
        for i, _ in enumerate(pool.imap_unordered(_encode_one, jobs), 1):
            if i % 100 == 0:
                print(f"  {i}/{len(jobs)}  ({time.time() - t0:.0f}s)")
    print(f"Done in {time.time() - t0:.0f}s")
    return out_dir


def load_pieces(data_dir, max_pieces=None, seed=0):
    """Load tokenized pieces (list of LongTensors). Optionally only a random subset."""
    files = sorted(Path(data_dir).glob("*.pickle"))
    if not files:
        raise FileNotFoundError(f"No tokenized pieces found in {data_dir}. Run tokenize_maestro first.")
    if max_pieces is not None and max_pieces < len(files):
        files = random.Random(seed).sample(files, max_pieces)
    pieces = []
    for f in files:
        with open(f, "rb") as fh:
            pieces.append(torch.tensor(pickle.load(fh), dtype=torch.long))
    return pieces


class MaestroDataset(Dataset):
    """
    Next-token prediction windows of length `seq_len` cut from tokenized pieces.

    random_crop=True  (training): every __getitem__ picks a random piece (weighted by its
                       length) and a random offset, so every epoch sees different windows.
                       An epoch has `samples_per_epoch` windows (default: n_tokens // seq_len).
    random_crop=False (validation/test): fixed, non-overlapping windows, so the loss is
                       comparable between epochs and between models.
    """
    def __init__(self, data_dir=None, seq_len=256, max_pieces=None, random_crop=True,
                 samples_per_epoch=None, pieces=None, seed=0):
        self.seq_len = seq_len
        self.random_crop = random_crop
        pieces = pieces if pieces is not None else load_pieces(data_dir, max_pieces, seed)
        self.pieces = [p for p in pieces if len(p) > seq_len + 1]
        self.n_tokens = sum(len(p) for p in self.pieces)

        if random_crop:
            lengths = np.array([len(p) - seq_len - 1 for p in self.pieces], dtype=np.float64)
            self.piece_probs = lengths / lengths.sum()
            self.samples_per_epoch = samples_per_epoch or self.n_tokens // seq_len
        else:
            self.index = [(i, s) for i, p in enumerate(self.pieces)
                          for s in range(0, len(p) - seq_len - 1, seq_len)]

    def __len__(self):
        return self.samples_per_epoch if self.random_crop else len(self.index)

    def __getitem__(self, idx):
        if self.random_crop:
            i = np.random.choice(len(self.pieces), p=self.piece_probs)
            start = np.random.randint(0, len(self.pieces[i]) - self.seq_len - 1)
        else:
            i, start = self.index[idx]
        window = self.pieces[i][start:start + self.seq_len + 1]
        return window[:-1], window[1:]


def _seed_worker(worker_id):
    # give every DataLoader worker its own numpy seed, otherwise all workers draw the same crops
    np.random.seed(torch.initial_seed() % 2**32)


def make_loaders(data_root=TOKENS_DIR, seq_len=256, batch_size=32, max_train_pieces=None,
                 max_val_pieces=None, samples_per_epoch=None, num_workers=0):
    data_root = Path(data_root)
    train = MaestroDataset(data_root / "train", seq_len, max_train_pieces, random_crop=True,
                           samples_per_epoch=samples_per_epoch)
    valid = MaestroDataset(data_root / "val", seq_len, max_val_pieces, random_crop=False)
    print(f"train: {len(train.pieces)} pieces, {train.n_tokens:,} tokens, {len(train)} windows/epoch")
    print(f"valid: {len(valid.pieces)} pieces, {valid.n_tokens:,} tokens, {len(valid)} windows")
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    wif = _seed_worker if num_workers else None
    return (DataLoader(train, shuffle=False, worker_init_fn=wif, persistent_workers=num_workers > 0, **kw),
            DataLoader(valid, shuffle=False, **kw))


# --------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------

def save_checkpoint(path, model, config, optimizer=None, scheduler=None, scaler=None,
                    epoch=None, history=None, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = dict(config=dict(config), model_state_dict=model.state_dict(), epoch=epoch,
                history=history or {}, extra=extra or {})
    if optimizer is not None:
        ckpt["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        ckpt["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        ckpt["scaler_state_dict"] = scaler.state_dict()
    tmp = path.with_suffix(".tmp")
    torch.save(ckpt, tmp)
    os.replace(tmp, path)  # atomic: a crash while saving never leaves a broken checkpoint


def export_checkpoint(src, dst, half=True):
    """Strip optimizer state (and optionally store weights as float16) for distribution."""
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    if half:
        sd = {k: v.half() if v.is_floating_point() else v for k, v in sd.items()}
    out = dict(config=ckpt["config"], model_state_dict=sd, epoch=ckpt.get("epoch"),
               history=ckpt.get("history", {}))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst)
    print(f"Exported {src} -> {dst} ({Path(dst).stat().st_size / 1e6:.1f} MB)")
    return dst


def load_model(path, model_class, device=None):
    """
    Build `model_class(**config)` from the config stored in a checkpoint and load the weights.
    Returns (model, checkpoint).
    """
    device = device or get_device()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = model_class(**ckpt["config"])
    sd = {k: v.float() if v.is_floating_point() else v for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(sd)
    return model.to(device).eval(), ckpt


def load_pretrained(name, model_class, device=None):
    """
    Load one of the pretrained checkpoints in PRETRAINED (downloading it if needed) into
    a model of class `model_class` (e.g. the Transformer class defined in the notebook).
    """
    info = PRETRAINED[name]
    path = CHECKPOINT_DIR / info["path"]
    if not path.exists():
        if not info["url"]:
            raise FileNotFoundError(
                f"Pretrained checkpoint '{name}' not found at {path} and no download URL is set "
                f"in PRETRAINED. Train it with 06-transformers-pretraining-colab.ipynb first.")
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {info['url']} ...")
        tmp = path.with_suffix(".tmp")
        urllib.request.urlretrieve(info["url"], tmp)
        if not zipfile.is_zipfile(tmp):  # .pt files are zip archives; a wrong link returns a web page
            tmp.unlink()
            raise RuntimeError(f"{info['url']} is not a checkpoint file. Is the share link correct and public?")
        os.replace(tmp, path)  # an interrupted download never leaves a broken checkpoint
    model, ckpt = load_model(path, model_class, device)
    print(f"Loaded pretrained {name}: {sum(p.numel() for p in model.parameters()):,} parameters, "
          f"trained {(ckpt.get('epoch') or 0) + 1} epochs")
    return model, ckpt


# --------------------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------------------

def _sample(logits, temperature=1.0, top_k=None):
    logits = logits.float()
    logits[..., PAD_TOKEN] = float("-inf")  # never generate padding
    if temperature <= 0:
        return logits.argmax(-1, keepdim=True)
    logits = logits / temperature
    if top_k:
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    return torch.multinomial(torch.softmax(logits, dim=-1), 1)


@torch.no_grad()
def generate(model, prompt, n_tokens=1000, temperature=1.0, top_k=None, context_window=None,
             device=None, seed=None, progress=True):
    """
    Autoregressively continue `prompt` (list/tensor of tokens) by `n_tokens` tokens.

    Models whose forward() accepts `return_state` (like LSTMModel): the prompt is read once,
    then the hidden state is carried forward.
    All other models (Transformer, the CNN-LSTM from lesson 5): at every step the last
    `context_window` tokens are fed to the model (default: model.context_window or 256).

    Returns the full sequence (prompt + continuation) as a list of ints.
    """
    device = device or next(model.parameters()).device
    if seed is not None:
        torch.manual_seed(seed)
    model.eval()
    seq = torch.as_tensor(list(prompt), dtype=torch.long, device=device).unsqueeze(0)
    t0 = time.time()

    import inspect
    if "return_state" in inspect.signature(model.forward).parameters:
        # recurrent model that can return its state: read the prompt once, then carry the state forward
        logits, state = model(seq, return_state=True)
        for i in range(n_tokens):
            nxt = _sample(logits[:, -1], temperature, top_k)
            seq = torch.cat([seq, nxt], dim=1)
            logits, state = model(nxt, state, return_state=True)
    else:
        ctx = context_window or getattr(model, "context_window", 256)
        for i in range(n_tokens):
            logits = model(seq[:, -ctx:])
            seq = torch.cat([seq, _sample(logits[:, -1], temperature, top_k)], dim=1)
            if progress and (i + 1) % 250 == 0:
                print(f"  {i + 1}/{n_tokens} tokens ({time.time() - t0:.0f}s)")
    return seq[0].tolist()


def tokens_to_midi(tokens, path=None):
    """Decode event tokens to a pretty_midi.PrettyMIDI object (and optionally write a .mid file)."""
    import contextlib, io
    tokens = [int(t) for t in tokens if 0 <= int(t) < N_EVENTS]
    # the decoder prints a line for every NOTE_OFF without matching NOTE_ON; silence that
    with contextlib.redirect_stdout(io.StringIO()):
        return _processor().decode_midi(tokens, file_path=str(path) if path else None)


def midi_to_audio(pm, sample_rate=22050, max_seconds=None):
    """
    Very small additive 'piano-ish' synthesizer (no external dependencies):
    each note is a few decaying harmonics with a short release, loudness from velocity.
    """
    notes = [n for inst in pm.instruments for n in inst.notes]
    if not notes:
        return np.zeros(sample_rate, dtype=np.float32)
    end = max(n.end for n in notes) + 1.0
    if max_seconds:
        end = min(end, max_seconds)
    out = np.zeros(int(end * sample_rate) + 1, dtype=np.float32)
    harmonics = np.array([1.0, 0.5, 0.25, 0.12])
    for n in notes:
        if n.start >= end:
            continue
        f0 = 440.0 * 2 ** ((n.pitch - 69) / 12)
        dur = min(n.end - n.start, 8.0)
        length = int((dur + 0.3) * sample_rate)
        t = np.arange(length) / sample_rate
        decay = np.exp(-t * (1.0 + f0 / 400.0))          # higher notes decay faster
        release = np.clip(1 - (t - dur) / 0.3, 0, 1)      # 300 ms release after note off
        attack = np.clip(t / 0.005, 0, 1)
        partials = sum(a * np.sin(2 * np.pi * f0 * (k + 1) * t)
                       for k, a in enumerate(harmonics) if f0 * (k + 1) < sample_rate / 2)
        wave = (n.velocity / 127.0) * attack * decay * release * partials
        s = int(n.start * sample_rate)
        e = min(s + length, len(out))
        out[s:e] += wave[:e - s]
    peak = np.abs(out).max()
    return out / peak * 0.8 if peak > 0 else out


def play(tokens_or_midi, sample_rate=22050, max_seconds=60):
    """Return an IPython Audio widget for tokens or a PrettyMIDI object."""
    from IPython.display import Audio
    pm = tokens_or_midi if hasattr(tokens_or_midi, "instruments") else tokens_to_midi(tokens_or_midi)
    return Audio(midi_to_audio(pm, sample_rate, max_seconds), rate=sample_rate)


def tokens_to_seconds(tokens):
    """Duration covered by a token sequence (sum of TIME_SHIFT events, 10 ms each)."""
    return sum(t - 255 for t in tokens if 256 <= t < 356) / 100.0


# --------------------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------------------

def plot_piano_rolls(rolls, fs=50, max_seconds=None, prompt_seconds=None):
    """
    rolls: dict {title: tokens or PrettyMIDI}. Plots the piano rolls below each other
    with a shared time axis. `prompt_seconds` draws a line where the prompt ends.
    """
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(rolls), 1, figsize=(14, 2.6 * len(rolls)), sharex=True, squeeze=False)
    for ax, (title, x) in zip(axes[:, 0], rolls.items()):
        pm = x if hasattr(x, "instruments") else tokens_to_midi(x)
        roll = pm.get_piano_roll(fs=fs)[21:109]  # piano range A0..C8
        if max_seconds:
            roll = roll[:, :int(max_seconds * fs)]
        ax.imshow(roll > 0, aspect="auto", origin="lower", cmap="Greys", interpolation="nearest",
                  extent=[0, roll.shape[1] / fs, 21, 109])
        if prompt_seconds:
            ax.axvline(prompt_seconds, color="C3", lw=1.5, ls="--")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel("pitch")
    axes[-1, 0].set_xlabel("time [s]")
    plt.tight_layout(); plt.show()


def plot_history(histories, metric="loss"):
    """Plot train (dashed) and validation (solid) curves for one or several models."""
    import matplotlib.pyplot as plt
    if not isinstance(histories, dict) or "train_loss" in histories:
        histories = {"model": histories}
    plt.figure(figsize=(9, 4))
    for i, (label, h) in enumerate(histories.items()):
        c = f"C{i}"
        x = range(1, len(h[f"val_{metric}"]) + 1)
        plt.plot(x, h[f"train_{metric}"], "--", color=c, label=f"{label} (train)")
        plt.plot(x, h[f"val_{metric}"], "-", color=c, label=f"{label} (val)")
    plt.xlabel("epoch"); plt.ylabel(metric); plt.grid(alpha=0.3); plt.legend()
    plt.tight_layout(); plt.show()




@torch.no_grad()
def loss_by_position(model, loader, device=None, max_batches=50):
    """
    Average loss at every position of the window: position t is predicted from t previous
    tokens. A model that uses long-range context keeps improving with t; a model that
    'forgets' flattens out early. Returns a numpy array of length seq_len.
    """
    device = device or next(model.parameters()).device
    model.eval()
    total, n = None, 0
    for i, (src, tgt) in enumerate(loader):
        if i >= max_batches:
            break
        src, tgt = src.to(device), tgt.to(device)
        logits = model(src).float()
        loss = F.cross_entropy(logits.transpose(1, 2), tgt, reduction="none").sum(0)  # (T,)
        total = loss if total is None else total + loss
        n += src.size(0)
    return (total / n).cpu().numpy()


@torch.no_grad()
def get_attention(model, tokens, device=None):
    """Run the Transformer on `tokens` and return attention weights: tensor (layers, heads, T, T)."""
    device = device or next(model.parameters()).device
    model.eval()
    x = torch.as_tensor(list(tokens), dtype=torch.long, device=device).unsqueeze(0)
    _, attention = model(x, return_attention=True)
    return torch.stack([a[0] for a in attention]).float().cpu()


def plot_attention(attention, layer=0, heads=None, tokens=None, cols=4, size=None):
    """Heatmaps of the attention weights of one layer (all heads by default)."""
    import matplotlib.pyplot as plt
    heads = list(range(attention.shape[1])) if heads is None else heads
    rows = math.ceil(len(heads) / cols)
    size = size or (4 if len(heads) > 1 else 6)
    fig, axes = plt.subplots(rows, min(cols, len(heads)), figsize=(size * min(cols, len(heads)), size * rows),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, h in zip(axes.flat, heads):
        a = attention[layer, h].numpy()
        # power scaling makes the weak long-range stripes visible next to the strong diagonal
        ax.imshow(a ** 0.5, cmap="magma", interpolation="nearest")
        ax.set_title(f"layer {layer}, head {h}")
        ax.set_xlabel("key position (attended to)"); ax.set_ylabel("query position")
        ax.axis("on")
    plt.tight_layout(); plt.show()


def mean_attention_distance(attention):
    """
    For every layer and head: how far back (in tokens) does a query look on average?
    distance(q) = sum_k attention[q, k] * (q - k). Returns array (layers, heads).
    """
    L, H, T, _ = attention.shape
    q = torch.arange(T).view(T, 1)
    k = torch.arange(T).view(1, T)
    dist = (q - k).clamp(min=0).float()
    return (attention * dist).sum(-1).mean(-1).numpy()


def plot_attention_distance(attention, seconds_per_token=None):
    import matplotlib.pyplot as plt
    d = mean_attention_distance(attention)
    L, H = d.shape
    plt.figure(figsize=(9, 4))
    for h in range(H):
        plt.scatter(np.arange(L), d[:, h], color="C0", alpha=0.6)
    plt.plot(np.arange(L), d.mean(1), color="C3", label="mean over heads")
    plt.xlabel("layer"); plt.ylabel("mean attention distance [tokens]")
    plt.title("How far back does each attention head look?")
    if seconds_per_token:
        ax2 = plt.gca().secondary_yaxis("right", functions=(lambda x: x * seconds_per_token,
                                                             lambda s: s / seconds_per_token))
        ax2.set_ylabel("≈ seconds")
    plt.xticks(range(L)); plt.grid(alpha=0.3); plt.legend(); plt.tight_layout(); plt.show()
