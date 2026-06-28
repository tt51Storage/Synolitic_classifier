"""
==========================================================================
Feature extraction for the SGNN / Fisher error-corrector pipeline
==========================================================================

This module fine-tunes a classifier on a labelled dataset, runs it on a
held-out validation set, and saves three .npz files describing which
samples were misclassified together with a vector representation of each
sample (the activations of the layer just before the final classifier head).

Three extraction backends are provided:

    extract_features_text(...)
        Fine-tunes a HuggingFace transformer (default: DistilBERT) on a
        text-classification dataset (default: AG News) and hooks the
        pre_classifier layer to capture 768-dim feature vectors.

    extract_features_tabular(...)
        Trains a small MLP on a tabular dataset and uses the last hidden
        layer activations as the feature vectors.  Demonstrated on
        sklearn's breast-cancer dataset.

    extract_features_image(...)
        Fine-tunes a torchvision CNN (ResNet-18/50, MobileNet-V2) on a
        torchvision image dataset (CIFAR-10/100, Fashion-MNIST, STL-10,
        SVHN, Oxford-Pets, Flowers-102, Food-101) and captures the
        penultimate layer (input to the classifier head).

All three backends produce the same output schema, so everything
downstream (SGNN / Fisher correctors, visualisation) is dataset-agnostic.

Output files (written to OUTPUT_DIR)
------------------------------------
    misclassified_features.npz   features for ERRORS only
    correct_features.npz         features for correct predictions
    all_features.npz             everything, with a boolean error mask
                                 (this is the file the corrector reads)

Each .npz contains:
    features          (n, D)   penultimate-layer activations
    true_labels       (n,)     ground-truth class indices
    predicted_labels  (n,)     model predictions
    is_error          (n,) bool         (only in all_features.npz)
    texts             (n,) object       raw texts; for tabular / image
                                        data this holds short string
                                        descriptions (e.g. row indices)
                                        so the schema stays the same.

Install
-------
    pip install torch torchvision transformers datasets numpy scikit-learn

Usage examples
--------------

    # ---- Text / LLM example (current default) ----------------------
    from feature_extraction import extract_features_text
    extract_features_text(
        model_name   = "distilbert-base-uncased",
        dataset_name = "ag_news",
        n_train      = 100,
        n_val        = 100,
        epochs       = 10,
        seed         = 28,
        output_dir   = "error_features",
    )

    # ---- Tabular example (breast cancer) ---------------------------
    # No HuggingFace, no GPU required.
    from feature_extraction import extract_features_tabular
    from sklearn.datasets import load_breast_cancer
    bc = load_breast_cancer()
    extract_features_tabular(
        X            = bc.data,            # (569, 30)
        y            = bc.target,          # (569,)  binary
        label_names  = bc.target_names,    # ['malignant','benign']
        n_train      = 200,
        n_val        = 200,
        epochs       = 200,
        hidden_dims  = (32, 16),           # last hidden = 16-dim features
        seed         = 28,
        output_dir   = "error_features_bc",
    )

    # ---- Computer-vision example (CIFAR-10 + ResNet-18) ------------
    from feature_extraction import extract_features_image
    extract_features_image(
        model_name   = "resnet18",
        dataset_name = "cifar10",
        pretrained   = True,
        n_train      = 500,
        n_val        = 500,
        epochs       = 5,
        seed         = 28,
        output_dir   = "error_features_cifar10",
    )
    # -> 512-dim features (use FEATURE_DIM=512 in the notebook)

    # ---- Other tabular datasets -----------------------------------
    # Any (X, y) pair works.  E.g. iris, wine, digits, or your own CSV
    # loaded with pandas:
    #     df = pd.read_csv("my_data.csv")
    #     X = df.drop(columns=["label"]).values
    #     y = df["label"].values
"""

import os
import sys
import warnings
import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)


# =====================================================================
# Shared helpers
# =====================================================================
def _save_three_npz(features, preds, labels, texts, output_dir):
    """
    Write the three canonical .npz files used by the downstream corrector.
    """
    err_mask = preds != labels
    ok_mask  = ~err_mask
    texts_arr = np.array(texts, dtype=object)

    os.makedirs(output_dir, exist_ok=True)

    def _save(fname, mask, tag):
        path = os.path.join(output_dir, fname)
        np.savez(
            path,
            features         = features[mask],
            true_labels      = labels[mask],
            predicted_labels = preds[mask],
            texts            = texts_arr[mask],
        )
        print(f"  {tag:30s} -> {fname}  "
              f"({int(mask.sum())} samples, dim {features.shape[1]})")

    print()
    _save("misclassified_features.npz", err_mask, "Misclassified samples")
    _save("correct_features.npz",       ok_mask,  "Correctly classified")

    all_path = os.path.join(output_dir, "all_features.npz")
    np.savez(
        all_path,
        features         = features,
        true_labels      = labels,
        predicted_labels = preds,
        is_error         = err_mask,
        texts            = texts_arr,
    )
    print(f"  {'All samples + error mask':30s} -> all_features.npz  "
          f"({len(labels)} samples)")
    print(f"\nAll outputs written to: {os.path.abspath(output_dir)}/")


def verify_saved_files(output_dir):
    """Quick sanity-check: load every .npz and print shapes."""
    print("\n-- Verification --")
    for fname in ["misclassified_features.npz",
                  "correct_features.npz",
                  "all_features.npz"]:
        path = os.path.join(output_dir, fname)
        d = np.load(path, allow_pickle=True)
        parts = ", ".join(f"{k}: {d[k].shape}" for k in d.files)
        print(f"  {fname}  ->  {parts}")


# =====================================================================
# Text / LLM backend
# =====================================================================
def _pick_torch_device():
    """Return the best available PyTorch device."""
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def extract_features_text(
    model_name    = "distilbert-base-uncased",
    dataset_name  = "ag_news",
    n_train       = 100,
    n_val         = 100,
    max_len       = 128,
    batch_size    = 16,
    epochs        = 10,
    lr            = 2e-5,
    seed          = 28,
    output_dir    = "error_features",
):
    """
    Fine-tune a HuggingFace text classifier and extract penultimate
    features for every validation sample.

    For DistilBertForSequenceClassification the architecture is

        distilbert (transformer body)
            v   [CLS] hidden state (768-dim)
        pre_classifier (Linear 768->768 + ReLU)   <-- we hook HERE
            v
        classifier     (Linear 768->num_labels)

    so the captured tensor is the 768-dim feature vector just before
    the final classification head.
    """
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, Dataset
        from transformers import (
            DistilBertTokenizer,
            DistilBertForSequenceClassification,
            get_linear_schedule_with_warmup,
        )
        from datasets import load_dataset
        from sklearn.metrics import classification_report, confusion_matrix
    except ImportError as e:
        sys.exit(
            f"Missing package: {e}\n"
            "Install with: pip install torch transformers datasets scikit-learn"
        )

    # -- internal helper classes ------------------------------------
    class _SimpleDataset(Dataset):
        def __init__(self, encodings, labels):
            self.enc = encodings
            self.lab = labels
        def __len__(self):
            return len(self.lab)
        def __getitem__(self, i):
            item = {k: v[i] for k, v in self.enc.items()}
            item["labels"] = torch.tensor(self.lab[i], dtype=torch.long)
            return item

    class _HookCapture:
        """Forward-hook helper that captures the output of one layer."""
        def __init__(self):
            self._buf, self._hook = [], None
        def attach(self, layer):
            self._hook = layer.register_forward_hook(self._fn)
        def _fn(self, module, inp, out):
            self._buf.append(out.detach().cpu())
        def harvest(self):
            if not self._buf:
                return torch.empty(0)
            t = torch.cat(self._buf, dim=0); self._buf.clear(); return t
        def detach(self):
            if self._hook is not None:
                self._hook.remove(); self._hook = None

    device = _pick_torch_device()
    print("=" * 65)
    print(" Fine-tune {} -> extract penultimate features".format(model_name))
    print("=" * 65)
    print(f"  Device   : {device}")
    print(f"  Model    : {model_name}")
    print(f"  Dataset  : {dataset_name}")
    print(f"  Train/Val: {n_train} / {n_val}")
    print()

    tokenizer = DistilBertTokenizer.from_pretrained(model_name)

    # ---- data --------------------------------------------------------
    print(f"Loading {dataset_name} (test split) ...")
    ds = load_dataset(dataset_name, split="test", download_mode="force_redownload")
    label_names = ds.features["label"].names

    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(ds))[: n_train + n_val]
    sub = ds.select(idx.tolist())

    train_texts,  train_labels = sub["text"][:n_train], sub["label"][:n_train]
    val_texts,    val_labels   = sub["text"][n_train:],  sub["label"][n_train:]

    def tok(texts):
        return tokenizer(texts, truncation=True, padding=True,
                         max_length=max_len, return_tensors="pt")

    train_dl = DataLoader(_SimpleDataset(tok(train_texts), train_labels),
                          batch_size=batch_size, shuffle=True)
    val_dl   = DataLoader(_SimpleDataset(tok(val_texts),   val_labels),
                          batch_size=batch_size, shuffle=False)

    # ---- model -------------------------------------------------------
    model = DistilBertForSequenceClassification.from_pretrained(
        model_name, num_labels=len(label_names)
    ).to(device)

    # ---- fine-tune ---------------------------------------------------
    print(f"Fine-tuning on {n_train} training samples ...")
    model.train()
    optim_ = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_dl) * epochs
    sched = get_linear_schedule_with_warmup(
        optim_, num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )
    for epoch in range(1, epochs + 1):
        run_loss, correct, total = 0.0, 0, 0
        for batch in train_dl:
            ids  = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labs = batch["labels"].to(device)
            optim_.zero_grad()
            out = model(input_ids=ids, attention_mask=mask, labels=labs)
            out.loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim_.step(); sched.step()
            run_loss += out.loss.item() * labs.size(0)
            correct  += (out.logits.argmax(-1) == labs).sum().item()
            total    += labs.size(0)
        print(f"  epoch {epoch}/{epochs}  "
              f"loss={run_loss/total:.4f}  acc={correct/total:.3f}")

    # ---- validate + extract -----------------------------------------
    print(f"\nValidating on {n_val} held-out samples ...")
    hook = _HookCapture()
    hook.attach(model.pre_classifier)              # penultimate layer
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in val_dl:
            ids  = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            out  = model(input_ids=ids, attention_mask=mask)
            all_preds.append(out.logits.argmax(-1).cpu())
            all_labels.append(batch["labels"])
    features = hook.harvest().numpy()
    hook.detach()
    preds  = torch.cat(all_preds).numpy()
    labels = torch.cat(all_labels).numpy()

    # ---- metrics + save ---------------------------------------------
    acc = (preds == labels).mean()
    n_err = int((preds != labels).sum())
    print(f"\n  Validation accuracy : {acc:.3f}  "
          f"({int(acc*len(labels))}/{len(labels)})")
    print(f"  Errors              : {n_err}\n")
    print(classification_report(labels, preds,
                                target_names=label_names, digits=3))
    print("Confusion matrix:")
    print(confusion_matrix(labels, preds))

    _save_three_npz(features, preds, labels, val_texts, output_dir)
    verify_saved_files(output_dir)
    print("\nDone.")


# =====================================================================
# Tabular backend
# =====================================================================
def extract_features_tabular(
    X,
    y,
    label_names = None,
    n_train     = 200,
    n_val       = 200,
    epochs      = 200,
    batch_size  = 32,
    lr          = 1e-3,
    hidden_dims = (32, 16),
    seed        = 28,
    output_dir  = "error_features_tabular",
):
    """
    Train a small MLP on tabular data and extract the activations of its
    last hidden layer for every validation sample.

    Parameters
    ----------
    X : (N, D)  ndarray   feature matrix
    y : (N,)    ndarray   integer class labels
    label_names : list of str, optional
        Display names for classes.  If None, uses str(class_idx).
    hidden_dims : tuple
        MLP hidden layer sizes.  The LAST entry is the dimensionality
        of the extracted feature vector (analogous to DistilBERT's 768).

    Worked example (breast cancer)
    ------------------------------
        from sklearn.datasets import load_breast_cancer
        bc = load_breast_cancer()
        extract_features_tabular(
            X = bc.data, y = bc.target,
            label_names = bc.target_names,
            hidden_dims = (32, 16),
            output_dir  = "error_features_bc",
        )

    Notes
    -----
    The output schema is identical to extract_features_text(), so you
    can plug `output_dir` straight into the SGNN / Fisher pipeline.
    """
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import classification_report, confusion_matrix
    except ImportError as e:
        sys.exit(f"Missing package: {e}\n"
                 "Install with: pip install torch scikit-learn")

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    N, D = X.shape
    n_classes = int(y.max()) + 1
    if label_names is None:
        label_names = [str(c) for c in range(n_classes)]

    # ---- shuffle + split --------------------------------------------
    rng = np.random.RandomState(seed)
    idx = rng.permutation(N)
    if n_train + n_val > N:
        sys.exit(f"n_train ({n_train}) + n_val ({n_val}) > N ({N})")
    tr_idx = idx[:n_train]
    va_idx = idx[n_train: n_train + n_val]

    # ---- standardise on training data -------------------------------
    scaler = StandardScaler().fit(X[tr_idx])
    X_tr = scaler.transform(X[tr_idx])
    X_va = scaler.transform(X[va_idx])
    y_tr, y_va = y[tr_idx], y[va_idx]

    device = _pick_torch_device()
    print("=" * 65)
    print(" Train MLP on tabular data -> extract last hidden activations")
    print("=" * 65)
    print(f"  Device   : {device}")
    print(f"  Shape    : X={X.shape}, classes={n_classes}")
    print(f"  Train/Val: {n_train} / {n_val}")
    print(f"  Hidden   : {hidden_dims} (feature dim = {hidden_dims[-1]})")
    print()

    # ---- MLP definition ---------------------------------------------
    layers = []
    prev = D
    for h in hidden_dims:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    backbone = nn.Sequential(*layers).to(device)         # ends in ReLU
    head     = nn.Linear(prev, n_classes).to(device)     # final layer

    optim_ = torch.optim.AdamW(
        list(backbone.parameters()) + list(head.parameters()),
        lr=lr, weight_decay=1e-4,
    )
    crit = nn.CrossEntropyLoss()

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size, shuffle=True,
    )

    # ---- train -------------------------------------------------------
    backbone.train(); head.train()
    for epoch in range(1, epochs + 1):
        run_loss, correct, total = 0.0, 0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optim_.zero_grad()
            logits = head(backbone(xb))
            loss = crit(logits, yb)
            loss.backward(); optim_.step()
            run_loss += loss.item() * yb.size(0)
            correct  += (logits.argmax(-1) == yb).sum().item()
            total    += yb.size(0)
        if epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs:
            print(f"  epoch {epoch:>4}/{epochs}  "
                  f"loss={run_loss/total:.4f}  acc={correct/total:.3f}")

    # ---- validate + extract -----------------------------------------
    print(f"\nValidating on {n_val} held-out samples ...")
    backbone.eval(); head.eval()
    with torch.no_grad():
        Xv = torch.from_numpy(X_va).to(device)
        feats  = backbone(Xv).cpu().numpy()              # (n_val, hidden_dims[-1])
        logits = head(torch.from_numpy(feats).to(device)).cpu().numpy()
    preds  = logits.argmax(-1)
    labels = y_va

    acc = (preds == labels).mean()
    n_err = int((preds != labels).sum())
    print(f"\n  Validation accuracy : {acc:.3f}  "
          f"({int(acc*len(labels))}/{len(labels)})")
    print(f"  Errors              : {n_err}\n")
    print(classification_report(labels, preds,
                                target_names=list(label_names), digits=3))
    print("Confusion matrix:")
    print(confusion_matrix(labels, preds))

    # use row indices as "texts" so the schema matches the LLM case
    val_texts = [f"row_{int(i)}" for i in va_idx]
    _save_three_npz(feats, preds, labels, val_texts, output_dir)
    verify_saved_files(output_dir)
    print("\nDone.")


# =====================================================================
# Image backend
# =====================================================================
def extract_features_image(
    model_name    = "resnet18",
    dataset_name  = "cifar10",
    pretrained    = True,
    n_train       = 500,
    n_val         = 500,
    epochs        = 5,
    batch_size    = 32,
    lr            = 1e-3,
    seed          = 28,
    output_dir    = "error_features_cv",
    data_root     = "./data",
    num_workers   = 2,
):
    """
    Fine-tune a torchvision CNN on a torchvision image dataset and
    extract penultimate-layer features (the input to the classifier head).

    Supported models  (penultimate dim)
    -----------------------------------
        resnet18         512
        resnet50        2048
        mobilenet_v2    1280

    Supported datasets
    ------------------
        cifar10        (10 classes, 32x32 RGB)
        cifar100       (100 classes, 32x32 RGB)
        fashion_mnist  (10 classes, 28x28 grayscale; auto-converted to RGB)
        stl10          (10 classes, 96x96 RGB)
        svhn           (10 classes, 32x32 RGB)
        oxford_iiit_pet (37 classes, varied RGB)
        flowers102     (102 classes, varied RGB)
        food101        (101 classes, varied RGB)

    With pretrained=True and a small n_train, accuracy ends up around
    70-90% on most datasets, giving plenty of errors for the corrector.
    For more classes (cifar100, food101, flowers102, oxford_iiit_pet)
    use resnet50 to keep the per-class accuracy reasonable but still
    leave 15-30% errors on a 500-sample training run.

    Recommended starting points
    ---------------------------
        cifar10        + resnet18,  500/500, 5 epochs   -> ~85% acc
        cifar100       + resnet50,  1000/500, 5 epochs  -> ~60-70% acc
        fashion_mnist  + resnet18,  500/500, 3 epochs   -> ~85-90% acc
        stl10          + resnet18,  500/500, 5 epochs   -> ~80% acc
        food101        + resnet50,  1500/500, 5 epochs  -> ~70-75% acc

    The output schema matches extract_features_text/tabular so the rest
    of the SGNN/Fisher pipeline plugs in unchanged.

    Worked example (CIFAR-10)
    -------------------------
        from feature_extraction import extract_features_image
        extract_features_image(
            model_name   = "resnet18",
            dataset_name = "cifar10",
            n_train      = 500,
            n_val        = 500,
            epochs       = 5,
            output_dir   = "error_features_cifar10",
        )
        # Then in the notebook:
        # INPUT_DIR   = "error_features_cifar10"
        # FEATURE_DIM = 512
        # CHUNKS      = [(5, 125), (130, 250), (255, 400), (405, 512)]

    Worked example (CIFAR-100 + ResNet-50)
    --------------------------------------
        extract_features_image(
            model_name   = "resnet50",
            dataset_name = "cifar100",
            n_train      = 1000, n_val = 500, epochs = 5,
            output_dir   = "error_features_cifar100",
        )
        # FEATURE_DIM = 2048
    """
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, Subset
        from torchvision import datasets, transforms, models
        from sklearn.metrics import classification_report, confusion_matrix
    except ImportError as e:
        sys.exit(
            f"Missing package: {e}\n"
            "Install with: pip install torch torchvision scikit-learn"
        )

    # ---- transforms (use ImageNet stats since backbones are pretrained)
    grayscale_datasets = {"fashion_mnist", "mnist", "kmnist", "qmnist"}
    is_grayscale = dataset_name in grayscale_datasets
    base_steps = [transforms.Resize((224, 224))]
    if is_grayscale:
        base_steps.append(transforms.Grayscale(num_output_channels=3))
    base_steps += [
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
    transform = transforms.Compose(base_steps)

    # ---- dataset selection (different torchvision APIs!) -----------
    print(f"Loading {dataset_name} ...")
    if dataset_name in ("cifar10", "cifar100", "fashion_mnist", "mnist"):
        ds_class = {
            "cifar10":       datasets.CIFAR10,
            "cifar100":      datasets.CIFAR100,
            "fashion_mnist": datasets.FashionMNIST,
            "mnist":         datasets.MNIST,
        }[dataset_name]
        train_ds = ds_class(data_root, train=True,  download=True, transform=transform)
        test_ds  = ds_class(data_root, train=False, download=True, transform=transform)
    elif dataset_name == "stl10":
        train_ds = datasets.STL10(data_root, split="train", download=True, transform=transform)
        test_ds  = datasets.STL10(data_root, split="test",  download=True, transform=transform)
    elif dataset_name == "svhn":
        train_ds = datasets.SVHN(data_root, split="train", download=True, transform=transform)
        test_ds  = datasets.SVHN(data_root, split="test",  download=True, transform=transform)
    elif dataset_name == "oxford_iiit_pet":
        train_ds = datasets.OxfordIIITPet(data_root, split="trainval", download=True, transform=transform)
        test_ds  = datasets.OxfordIIITPet(data_root, split="test",     download=True, transform=transform)
    elif dataset_name == "flowers102":
        train_ds = datasets.Flowers102(data_root, split="train", download=True, transform=transform)
        test_ds  = datasets.Flowers102(data_root, split="test",  download=True, transform=transform)
    elif dataset_name == "food101":
        train_ds = datasets.Food101(data_root, split="train", download=True, transform=transform)
        test_ds  = datasets.Food101(data_root, split="test",  download=True, transform=transform)
    else:
        sys.exit(f"Unknown dataset_name {dataset_name!r}.  Supported: "
                 "cifar10, cifar100, fashion_mnist, mnist, stl10, svhn, "
                 "oxford_iiit_pet, flowers102, food101")

    # label names
    if hasattr(train_ds, "classes") and train_ds.classes:
        label_names = list(train_ds.classes)
    else:
        # fallback: derive count from a sample of targets
        label_names = None

    # ---- subsample -------------------------------------------------
    rng = np.random.RandomState(seed)
    train_indices = rng.permutation(len(train_ds))[:n_train].tolist()
    val_indices   = rng.permutation(len(test_ds))[:n_val].tolist()
    train_subset  = Subset(train_ds, train_indices)
    val_subset    = Subset(test_ds,  val_indices)

    # infer n_classes from labels if needed
    if label_names is None:
        ys = []
        for i in range(min(2000, len(train_ds))):
            _, y = train_ds[i]
            ys.append(int(y))
        n_classes = max(ys) + 1
        label_names = [str(c) for c in range(n_classes)]
    else:
        n_classes = len(label_names)

    # ---- model setup -----------------------------------------------
    device = _pick_torch_device()
    if model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, n_classes)
        head    = model.fc
    elif model_name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, n_classes)
        head    = model.fc
    elif model_name == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, n_classes)
        head = model.classifier               # hook the whole Sequential
    else:
        sys.exit(f"Unknown model_name {model_name!r}.  Supported: "
                 "resnet18, resnet50, mobilenet_v2")
    model.to(device)

    print("=" * 65)
    print(f" Fine-tune {model_name} on {dataset_name} -> extract penultimate")
    print("=" * 65)
    print(f"  Device       : {device}")
    print(f"  Pretrained   : {pretrained}")
    print(f"  Train/Val    : {n_train} / {n_val}")
    print(f"  Classes      : {n_classes}")
    print()

    train_loader = DataLoader(train_subset, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers)
    val_loader   = DataLoader(val_subset,   batch_size=batch_size,
                              shuffle=False, num_workers=num_workers)

    # ---- fine-tune --------------------------------------------------
    optim_ = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit   = nn.CrossEntropyLoss()
    print(f"Fine-tuning for {epochs} epochs ...")
    model.train()
    for epoch in range(1, epochs + 1):
        run_loss, correct, total = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optim_.zero_grad()
            logits = model(xb)
            loss   = crit(logits, yb)
            loss.backward(); optim_.step()
            run_loss += loss.item() * yb.size(0)
            correct  += (logits.argmax(-1) == yb).sum().item()
            total    += yb.size(0)
        print(f"  epoch {epoch}/{epochs}  "
              f"loss={run_loss/total:.4f}  acc={correct/total:.3f}")

    # ---- hook penultimate features (input to head) ------------------
    captured = []
    def _pre_hook(module, inputs):
        captured.append(inputs[0].detach().cpu())
    handle = head.register_forward_pre_hook(_pre_hook)

    print(f"\nValidating on {n_val} held-out samples ...")
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            logits = model(xb.to(device))
            all_preds.append(logits.argmax(-1).cpu())
            all_labels.append(yb)
    handle.remove()

    features = torch.cat(captured).numpy()
    features = features.reshape(features.shape[0], -1)   # flatten if (B,C,1,1)
    preds    = torch.cat(all_preds).numpy()
    labels   = torch.cat(all_labels).numpy()

    # ---- metrics + save --------------------------------------------
    acc   = (preds == labels).mean()
    n_err = int((preds != labels).sum())
    print(f"\n  Validation accuracy : {acc:.3f}  "
          f"({int(acc*len(labels))}/{len(labels)})")
    print(f"  Errors              : {n_err}\n")
    # cap label_names display for very-many-class datasets
    show_names = label_names if len(label_names) <= 20 else None
    print(classification_report(labels, preds,
                                target_names=show_names, digits=3,
                                zero_division=0))
    if n_classes <= 20:
        print("Confusion matrix:")
        print(confusion_matrix(labels, preds))

    # row indices as "texts" so the schema matches the LLM/tabular cases
    val_texts = [f"{dataset_name}_idx_{int(i)}" for i in val_indices]
    _save_three_npz(features, preds, labels, val_texts, output_dir)
    verify_saved_files(output_dir)
    print("\nDone.")


# =====================================================================
# Stand-alone CLI
# =====================================================================
if __name__ == "__main__":
    # default: reproduce the original AG News + DistilBERT run
    extract_features_text(
        model_name   = "distilbert-base-uncased",
        dataset_name = "ag_news",
        n_train      = 100,
        n_val        = 100,
        epochs       = 10,
        seed         = 28,
        output_dir   = "error_features",
    )
