"""Deep learning models backed by PyTorch Lightning.

All models are optional. Install with:
    uv sync --extra torch

Models exposed:
    MLP          — Multi-layer perceptron
    CNN          — 1-D convolutional network
    CausalCNN    — Dilated/causal convolutional network
    GRU          — Gated recurrent unit
    Transformer  — Multi-head self-attention encoder
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Union

import numpy as np

from .base import BaseModel


# ---------------------------------------------------------------------------
# Helper: lazy import guard
# ---------------------------------------------------------------------------

def _require_torch() -> tuple:
    """Return (torch, nn, lightning) or raise a helpful ImportError."""
    try:
        import torch
        import torch.nn as nn
        import lightning as L
        return torch, nn, L
    except ImportError as exc:
        raise ImportError(
            "PyTorch and Lightning are not installed. "
            "Install them with: uv sync --extra torch"
        ) from exc


# ---------------------------------------------------------------------------
# LightningModel — shared base (not exported)
# ---------------------------------------------------------------------------

class LightningModel(BaseModel):
    """Shared PyTorch Lightning base for all neural models.

    Subclasses must define ``self.net`` (a ``nn.Module``) in their
    ``__init__`` before calling super or before ``fit`` is called.
    """

    def __init__(self, task: str = "regression") -> None:
        super().__init__(task)
        self.net: Any = None  # set by subclass

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        val_split: float | bool = 0.1,
        max_epochs: int = 100,
        early_stopping: bool = True,
        patience: int = 10,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.01,
        **trainer_kwargs: Any,
    ) -> "LightningModel":
        """Train the model.

        Parameters
        ----------
        X, y : training data
        X_val, y_val : optional explicit validation set
        val_split : float fraction of training data used for validation
                    (ignored when X_val is provided). Set to False to skip.
        max_epochs : maximum training epochs
        early_stopping : whether to stop early based on val_loss
        patience : epochs without improvement before stopping
        batch_size : mini-batch size
        learning_rate : Adam learning rate
        weight_decay : Adam L2 penalty
        **trainer_kwargs : forwarded to pl.Trainer
        """
        torch, nn, L = _require_torch()
        from torch.utils.data import DataLoader, TensorDataset, random_split

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32 if self.task == "regression" else np.int64)

        # Store training config so configure_optimizers can access it
        self._lr = learning_rate
        self._wd = weight_decay

        # Build loss function
        self._loss_fn = nn.MSELoss() if self.task == "regression" else nn.CrossEntropyLoss()

        X_t = torch.from_numpy(X)
        y_t = torch.from_numpy(y)

        full_ds = TensorDataset(X_t, y_t)

        # Validation split
        if X_val is not None:
            X_val_t = torch.from_numpy(np.asarray(X_val, dtype=np.float32))
            y_val_t = torch.from_numpy(
                np.asarray(y_val, dtype=np.float32 if self.task == "regression" else np.int64)
            )
            train_ds = full_ds
            val_ds = TensorDataset(X_val_t, y_val_t)
        elif val_split and val_split is not False:
            n_val = max(1, int(len(full_ds) * val_split))
            n_train = len(full_ds) - n_val
            train_ds, val_ds = random_split(full_ds, [n_train, n_val])
        else:
            train_ds = full_ds
            val_ds = None

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size) if val_ds else None

        # Wrap net in a LightningModule adapter
        lit = _LitAdapter(self.net, self._loss_fn, learning_rate, weight_decay, self.task)

        callbacks = []
        if early_stopping and val_ds:
            from lightning.pytorch.callbacks import EarlyStopping

            callbacks.append(
                EarlyStopping(monitor="val_loss", patience=patience, mode="min")
            )

        trainer = L.Trainer(
            max_epochs=max_epochs,
            enable_progress_bar=False,
            enable_model_summary=False,
            callbacks=callbacks,
            **trainer_kwargs,
        )

        if val_loader:
            trainer.fit(lit, train_loader, val_loader)
        else:
            trainer.fit(lit, train_loader)

        self._model = lit  # store so save/load can reference it
        return self

    # ------------------------------------------------------------------
    # predict
    # ------------------------------------------------------------------

    def predict(self, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
        torch, nn, L = _require_torch()
        from torch.utils.data import DataLoader, TensorDataset

        if self._model is None:
            raise RuntimeError("Model has not been fitted yet.")

        X = np.asarray(X, dtype=np.float32)
        X_t = torch.from_numpy(X)
        ds = TensorDataset(X_t)
        loader = DataLoader(ds, batch_size=batch_size)

        self.net.eval()
        preds = []
        with torch.no_grad():
            for (batch,) in loader:
                out = self.net(batch)
                if self.task == "classification":
                    out = out.argmax(dim=-1)
                preds.append(out.cpu().numpy())

        return np.concatenate(preds, axis=0).squeeze()

    # ------------------------------------------------------------------
    # save / load (override to use torch.save)
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        torch, _, _ = _require_torch()
        if self.net is None:
            raise RuntimeError("Model has not been built yet.")
        torch.save(self.net.state_dict(), path)

    def load(self, path: str | Path) -> "LightningModel":
        torch, _, _ = _require_torch()
        if self.net is None:
            raise RuntimeError("net architecture must be built before loading weights.")
        self.net.load_state_dict(torch.load(path, map_location="cpu"))
        self._model = self.net  # mark as fitted
        return self


# ---------------------------------------------------------------------------
# Internal Lightning adapter
# ---------------------------------------------------------------------------

class _LitAdapter:
    """Wraps an nn.Module for use with pl.Trainer without subclassing."""

    def __new__(cls, net, loss_fn, lr, wd, task):
        torch, nn, L = _require_torch()

        class _Inner(L.LightningModule):
            def __init__(self):
                super().__init__()
                self.net = net
                self.loss_fn = loss_fn
                self.lr = lr
                self.wd = wd
                self.task = task

            def forward(self, x):
                return self.net(x)

            def _step(self, batch, stage):
                x, y = batch
                out = self(x)
                if self.task == "regression":
                    loss = self.loss_fn(out.squeeze(-1), y)
                else:
                    loss = self.loss_fn(out, y)
                self.log(f"{stage}_loss", loss, prog_bar=False, on_epoch=True)
                return loss

            def training_step(self, batch, _):
                return self._step(batch, "train")

            def validation_step(self, batch, _):
                return self._step(batch, "val")

            def configure_optimizers(self):
                return torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.wd)

        return _Inner()


# ---------------------------------------------------------------------------
# Activation helper
# ---------------------------------------------------------------------------

def _get_activation(name: str):
    torch, nn, _ = _require_torch()
    mapping = {
        "relu": nn.ReLU(),
        "leaky_relu": nn.LeakyReLU(),
        "tanh": nn.Tanh(),
        "sigmoid": nn.Sigmoid(),
        "gelu": nn.GELU(),
    }
    if name not in mapping:
        raise ValueError(f"Unknown activation {name!r}. Valid: {list(mapping)}")
    return mapping[name]


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------

class MLP(LightningModel):
    """Multi-layer perceptron.

    Parameters
    ----------
    input_dim : int
    output_dim : int, default 1
    hidden_dims : list[int], default [128]
    dropout : float, default 0.25
    batch_norm : bool, default False
    activation : str, default "relu"
    task : "regression" | "classification"
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 1,
        hidden_dims: List[int] = None,
        dropout: float = 0.25,
        batch_norm: bool = False,
        activation: str = "relu",
        task: str = "regression",
    ) -> None:
        super().__init__(task)
        if hidden_dims is None:
            hidden_dims = [128]

        torch, nn, _ = _require_torch()

        layers = []
        in_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            if batch_norm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(_get_activation(activation))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, output_dim))

        self.net = nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# CNN
# ---------------------------------------------------------------------------

class CNN(LightningModel):
    """1-D Convolutional Neural Network.

    Parameters
    ----------
    input_dim : int  — number of input channels (features at each position)
    hidden_dim : int, default 50
    output_dim : int, default 1
    kernel_size : int, default 6
    depth : int, default 1  — number of convolutional layers
    pooling_operation : "max" | "avg", default "max"
    activation : str, default "relu"
    task : "regression" | "classification"
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 50,
        output_dim: int = 1,
        kernel_size: int = 6,
        depth: int = 1,
        pooling_operation: str = "max",
        activation: str = "relu",
        task: str = "regression",
    ) -> None:
        super().__init__(task)
        torch, nn, _ = _require_torch()

        conv_layers = []
        in_ch = input_dim
        for _ in range(depth):
            conv_layers += [
                nn.Conv1d(in_ch, hidden_dim, kernel_size=kernel_size, padding=kernel_size // 2),
                _get_activation(activation),
            ]
            in_ch = hidden_dim

        pool = nn.AdaptiveMaxPool1d(1) if pooling_operation == "max" else nn.AdaptiveAvgPool1d(1)
        conv_layers.append(pool)

        class _CNNNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Sequential(*conv_layers)
                self.fc = nn.Linear(hidden_dim, output_dim)

            def forward(self, x):
                # x: (batch, features) → treat features as seq of length 1 each
                if x.dim() == 2:
                    x = x.unsqueeze(1)  # (B, 1, L)
                    x = x.expand(-1, input_dim, -1)  # (B, C, L) -- reuse dim
                    x = x.transpose(1, 2).contiguous()  # (B, L, C) not needed
                    # Actually for 1-D conv we need (B, C, L)
                    # Treat input as (B, input_dim, 1) single-position
                    x = x  # already (B, input_dim, 1) after unsqueeze+expand trick
                out = self.conv(x)  # (B, hidden_dim, 1)
                out = out.squeeze(-1)  # (B, hidden_dim)
                return self.fc(out)

        # Simpler: treat each sample's feature vector as a 1-D sequence
        class _SimpleConvNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Sequential(*conv_layers)
                self.fc = nn.Linear(hidden_dim, output_dim)

            def forward(self, x):
                # x: (B, F) — unsqueeze to (B, 1, F) for 1-D conv along F dimension
                x = x.unsqueeze(1)  # (B, 1, F)
                out = self.conv(x)   # (B, hidden_dim, 1)
                out = out.squeeze(-1)
                return self.fc(out)

        # Re-build with correct in_channels=1
        conv_layers2 = []
        in_ch = 1
        for i in range(depth):
            out_ch = hidden_dim
            conv_layers2 += [
                nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=kernel_size // 2),
                _get_activation(activation),
            ]
            in_ch = out_ch
        pool2 = nn.AdaptiveMaxPool1d(1) if pooling_operation == "max" else nn.AdaptiveAvgPool1d(1)
        conv_layers2.append(pool2)

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Sequential(*conv_layers2)
                self.fc = nn.Linear(hidden_dim, output_dim)

            def forward(self, x):
                x = x.unsqueeze(1)     # (B, 1, F)
                out = self.conv(x)      # (B, hidden_dim, 1)
                out = out.squeeze(-1)   # (B, hidden_dim)
                return self.fc(out)

        self.net = _Net()



# ---------------------------------------------------------------------------
# OligoGymCNN -- a faithful port of Roche's OligoGym CNN
# ---------------------------------------------------------------------------

class OligoGymCNN(LightningModel):
    """The OligoGym CNN, ported to match `Roche/OligoGym` `oligogym/models.py`.

    `CNN` above is OUR convolutional model and is deliberately left alone; this
    class exists so the published siRNA numbers can be reproduced rather than
    approximated. The two are genuinely different networks, and on one-hot
    sequence input the differences are not cosmetic:

      | | OligoGym (and this class) | our `CNN` |
      |---|---|---|
      | padding  | `padding=0`, an argument | hardcoded `kernel_size // 2` |
      | pooling  | `max_pool1d(kernel_size=2)` after EVERY conv layer | one `AdaptiveMaxPool1d(1)` at the end |
      | head     | flatten the whole pooled sequence into `LazyLinear` | linear over the pooled channel vector |

    Theirs carries positional structure all the way into a wide linear layer;
    ours collapses each channel to a single number first, discarding position.

    INPUT SHAPE. Their featurisers hand the CNN a 3-D array `(batch, length,
    channels)` and their `fit` transposes it to `(batch, channels, length)` for
    `Conv1d`. Ours flatten to 2-D. Both orderings are position-major over the
    same values, so a 2-D array is reshaped here using `seq_len` -- pass it, or
    pass 3-D input and it is used as-is.

    Training hyperparameters are NOT set here: `LightningModel.fit` already
    defaults to their values (Adam, lr 1e-3, weight decay 0.01, batch 32, 100
    epochs, early stopping on a validation split).
    """

    def __init__(
        self,
        input_dim: int | None = None,
        hidden_dim: int = 50,
        output_dim: int = 1,
        kernel_size: int = 6,
        padding: int = 0,
        depth: int = 1,
        pooling_operation: str = "max",
        activation: str = "relu",
        seq_len: int | None = None,
        task: str = "regression",
    ) -> None:
        super().__init__(task)
        torch, nn, _ = _require_torch()
        assert activation in ("relu", "leaky_relu"), "Activation undefined"
        assert pooling_operation in ("max", "avg"), "Pooling operation undefined"
        self.seq_len = seq_len
        self.n_channels = input_dim

        convs = nn.ModuleList()
        # LazyConv1d when the channel count is not given: the generic fit path
        # constructs a model from `BEST_CONFIGS` params alone and cannot know
        # how many one-hot channels a per-dataset vocabulary produced (5 and 9
        # on Huesken, 4 and 7 on Ichihara). Upstream hardcodes `input_dim`
        # because their featuriser hands the model a 3-D array; inferring it on
        # the first forward is the same number, arrived at later.
        convs.append(nn.Conv1d(input_dim, hidden_dim,
                               kernel_size=kernel_size, padding=padding)
                     if input_dim is not None else
                     nn.LazyConv1d(hidden_dim, kernel_size=kernel_size,
                                   padding=padding))
        for _ in range(depth - 1):
            convs.append(nn.Conv1d(hidden_dim, hidden_dim,
                                   kernel_size=kernel_size, padding=padding))

        class _OGNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv_layers = convs
                # LazyLinear because the flattened width depends on sequence
                # length, kernel size, padding and depth -- exactly as upstream.
                self.fc = nn.LazyLinear(output_dim)

            def forward(self, x):
                for conv in self.conv_layers:
                    x = conv(x)
                    x = (nn.functional.relu(x) if activation == "relu"
                         else nn.functional.leaky_relu(x))
                    x = (torch.max_pool1d(x, kernel_size=2)
                         if pooling_operation == "max"
                         else torch.avg_pool1d(x, kernel_size=2))
                x = torch.flatten(x, start_dim=1)
                return self.fc(x)

        self.net = _OGNet()

    def _to_conv_input(self, X):
        """`(batch, channels, length)`, from either 2-D or 3-D input."""
        import numpy as _np
        X = _np.asarray(X, dtype=_np.float32)
        if X.ndim == 2:
            if not self.seq_len:
                raise ValueError(
                    "OligoGymCNN received a flat 2-D feature matrix and cannot "
                    "recover the sequence axis. Pass seq_len=<positions> (the "
                    "one-hot encoder's max_len_), or hand it 3-D input.")
            if X.shape[1] % self.seq_len:
                raise ValueError(
                    f"{X.shape[1]} features do not divide into "
                    f"seq_len={self.seq_len} positions")
            chan = X.shape[1] // self.seq_len
            if self.n_channels not in (None, chan):
                raise ValueError(
                    f"input_dim={self.n_channels} contradicts the data: "
                    f"{X.shape[1]} features / seq_len={self.seq_len} = {chan}")
            self.n_channels = chan
            X = X.reshape(X.shape[0], self.seq_len, chan)
        # (batch, length, channels) -> (batch, channels, length), as upstream.
        return _np.ascontiguousarray(X.transpose(0, 2, 1))

    def fit(self, X, y, **kwargs):
        return super().fit(self._to_conv_input(X), y, **kwargs)

    def predict(self, X):
        return super().predict(self._to_conv_input(X))


# ---------------------------------------------------------------------------
# OligoBenchCNN -- OUR contribution: a CNN that can also read designed features
# ---------------------------------------------------------------------------

class OligoBenchCNN(LightningModel):
    """A two-branch CNN: the oligonucleotide as a sequence, plus flat features.

    NOT a reproduction. `OligoGymCNN` is the faithful port and must stay
    untouched; this is a deliberate extension, and its baseline number is NOT
    comparable with the published one.

    WHY IT EXISTS. `OligoGymCNN` reads a `(positions, channels)` one-hot and
    nothing else. LLM-designed features are positionless scalars -- GC content,
    hybridisation dG -- so concatenating them onto the flattened one-hot makes
    the sequence axis unrecoverable: 378 + 30 = 408 columns, and 408/42 is not
    an integer. This model keeps them apart:

        sequence -> Conv1d stack -> pool -> flatten -+
                                                     |-> concat -> Linear -> y
        designed features -> standardise ------------+

    THE SAME CLASS SERVES BOTH ARMS. With no designed features the second branch
    is absent and this is a plain conv net over the sequence, which is what the
    baseline arm fits. That identity is the point: a delta between the two arms
    is then a statement about the features, not about the predictor. Fitting the
    baseline with a different architecture would confound the two.

    STANDARDISATION happens INSIDE `fit`, from the training rows only, and the
    statistics are reused in `predict`. That placement is not incidental: the
    evaluation loop hands `fit` a single training fold, so scaling here is
    automatically fold-aware and cannot leak test statistics. Doing it outside,
    on the whole matrix, would leak -- and it is needed at all only because
    neural networks are not scale-invariant the way trees are. On real designed
    feature sets the column magnitudes span roughly three orders of magnitude,
    so without it the largest columns dominate the gradient.

    Zero-variance columns (designers do emit them) are divided by 1.0 rather
    than by 0.
    """

    def __init__(
        self,
        seq_len: int,
        n_seq_features: int | None = None,
        hidden_dim: int = 64,
        output_dim: int = 1,
        kernel_size: int = 3,
        padding: int = 0,
        depth: int = 1,
        pooling_operation: str = "max",
        activation: str = "relu",
        task: str = "regression",
    ) -> None:
        super().__init__(task)
        torch, nn, _ = _require_torch()
        assert activation in ("relu", "leaky_relu"), "Activation undefined"
        assert pooling_operation in ("max", "avg"), "Pooling operation undefined"
        self.seq_len = int(seq_len)
        self.n_seq_features = n_seq_features
        self._mu = None
        self._sd = None
        self.n_seq_runtime = n_seq_features or 0

        convs = nn.ModuleList()
        convs.append(nn.LazyConv1d(hidden_dim, kernel_size=kernel_size,
                                   padding=padding))
        for _ in range(depth - 1):
            convs.append(nn.Conv1d(hidden_dim, hidden_dim,
                                   kernel_size=kernel_size, padding=padding))

        outer = self

        class _HybridNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv_layers = convs
                # Lazy: the head's width is the flattened conv output plus
                # however many designed features arrived, neither known here.
                self.fc = nn.LazyLinear(output_dim)

            def forward(self, x):
                # ONE 2-D tensor arrives, not a tuple: the base class's fit
                # builds tensors and batches from a single array, so the two
                # blocks travel concatenated and are separated here. `outer`
                # carries the boundary and the sequence shape.
                n_seq = outer.n_seq_runtime
                seq, flat = x[:, :n_seq], x[:, n_seq:]
                seq = seq.reshape(seq.shape[0], outer.seq_len, -1)
                seq = seq.transpose(1, 2)          # (B, channels, positions)
                for conv in self.conv_layers:
                    seq = conv(seq)
                    seq = (nn.functional.relu(seq) if activation == "relu"
                           else nn.functional.leaky_relu(seq))
                    seq = (torch.max_pool1d(seq, kernel_size=2)
                           if pooling_operation == "max"
                           else torch.avg_pool1d(seq, kernel_size=2))
                seq = torch.flatten(seq, start_dim=1)
                if flat.shape[1]:
                    seq = torch.cat([seq, flat], dim=1)
                return self.fc(seq)

        self.net = _HybridNet()

    # -- splitting and scaling ---------------------------------------------

    def _split(self, X):
        """(sequence block, designed block), the second possibly empty."""
        import numpy as _np
        X = _np.asarray(X, dtype=_np.float32)
        n_seq = self.n_seq_features
        if n_seq is None:
            # No boundary given: the whole matrix is sequence, which is the
            # baseline arm. Checked rather than assumed.
            if X.shape[1] % self.seq_len:
                raise ValueError(
                    f"{X.shape[1]} features do not divide into "
                    f"seq_len={self.seq_len}; pass n_seq_features to say where "
                    f"the sequence block ends")
            n_seq = X.shape[1]
        if n_seq % self.seq_len:
            raise ValueError(
                f"n_seq_features={n_seq} is not a multiple of "
                f"seq_len={self.seq_len}")
        return X[:, :n_seq], X[:, n_seq:]

    def _prepare(self, X, fitting: bool):
        """One 2-D array: the sequence block untouched, the designed block scaled."""
        import numpy as _np
        seq, flat = self._split(X)
        self.n_seq_runtime = seq.shape[1]
        if flat.shape[1]:
            flat = _np.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)
            if fitting:
                self._mu = flat.mean(0)
                sd = flat.std(0)
                self._sd = _np.where(sd > 0, sd, 1.0)   # constant columns
            if self._mu is None:
                raise RuntimeError("predict() called before fit()")
            flat = (flat - self._mu) / self._sd
        return _np.ascontiguousarray(
            _np.hstack([seq, flat]).astype(_np.float32))

    def fit(self, X, y, **kwargs):
        return super().fit(self._prepare(X, fitting=True), y, **kwargs)

    def predict(self, X):
        return super().predict(self._prepare(X, fitting=False))

# ---------------------------------------------------------------------------
# CausalCNN
# ---------------------------------------------------------------------------

class CausalCNN(LightningModel):
    """Dilated / causal 1-D convolutional network.

    Uses causal padding so predictions at position t cannot depend on
    future positions.

    Parameters
    ----------
    input_dim : int
    hidden_dim : int, default 50
    output_dim : int, default 1
    kernel_size : int, default 6
    depth : int, default 1
    dilation_rates : int | list[int], default 1
    pooling_operation : "max" | "avg", default "max"
    activation : str, default "relu"
    task : "regression" | "classification"
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 50,
        output_dim: int = 1,
        kernel_size: int = 6,
        depth: int = 1,
        dilation_rates: Union[int, List[int]] = 1,
        pooling_operation: str = "max",
        activation: str = "relu",
        task: str = "regression",
    ) -> None:
        super().__init__(task)
        torch, nn, _ = _require_torch()

        if isinstance(dilation_rates, int):
            dilation_rates = [dilation_rates] * depth

        class _CausalConv1d(nn.Module):
            """Conv1d with causal (left) padding."""

            def __init__(self, in_ch, out_ch, ks, dilation):
                super().__init__()
                self.pad = (ks - 1) * dilation
                self.conv = nn.Conv1d(in_ch, out_ch, ks, dilation=dilation)

            def forward(self, x):
                import torch.nn.functional as F
                x = F.pad(x, (self.pad, 0))
                return self.conv(x)

        conv_layers = []
        in_ch = 1
        for i in range(depth):
            d = dilation_rates[i] if i < len(dilation_rates) else 1
            conv_layers += [
                _CausalConv1d(in_ch, hidden_dim, kernel_size, dilation=d),
                _get_activation(activation),
            ]
            in_ch = hidden_dim

        pool = nn.AdaptiveMaxPool1d(1) if pooling_operation == "max" else nn.AdaptiveAvgPool1d(1)
        conv_layers.append(pool)

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Sequential(*conv_layers)
                self.fc = nn.Linear(hidden_dim, output_dim)

            def forward(self, x):
                x = x.unsqueeze(1)
                out = self.conv(x)
                out = out.squeeze(-1)
                return self.fc(out)

        self.net = _Net()


# ---------------------------------------------------------------------------
# GRU
# ---------------------------------------------------------------------------

class GRU(LightningModel):
    """Gated Recurrent Unit.

    Parameters
    ----------
    input_dim : int  — feature dimension at each time step
    hidden_dim : int  — GRU hidden state size (required)
    output_dim : int, default 1
    num_layers : int, default 1
    task : "regression" | "classification"
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int = 1,
        num_layers: int = 1,
        task: str = "regression",
    ) -> None:
        super().__init__(task)
        torch, nn, _ = _require_torch()

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = nn.GRU(
                    input_size=input_dim,
                    hidden_size=hidden_dim,
                    num_layers=num_layers,
                    batch_first=True,
                )
                self.fc = nn.Linear(hidden_dim, output_dim)

            def forward(self, x):
                # x: (B, F) → treat as single-step sequence (B, 1, F)
                if x.dim() == 2:
                    x = x.unsqueeze(1)
                out, _ = self.gru(x)
                return self.fc(out[:, -1, :])

        self.net = _Net()


# ---------------------------------------------------------------------------
# Transformer
# ---------------------------------------------------------------------------

class Transformer(LightningModel):
    """Transformer encoder with optional positional encoding.

    Parameters
    ----------
    input_dim : int  — input feature dimension
    seq_len : int  — expected sequence length (for positional encoding)
    d_model : int, default 128
    nhead : int, default 8
    num_layers : int, default 6
    dim_feedforward : int, default 512
    output_dim : int, default 1
    dropout : float, default 0.1
    activation : str, default "relu"
    task : "regression" | "classification"
    use_positional_encoding : bool, default True
    """

    def __init__(
        self,
        input_dim: int,
        seq_len: int,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 512,
        output_dim: int = 1,
        dropout: float = 0.1,
        activation: str = "relu",
        task: str = "regression",
        use_positional_encoding: bool = True,
    ) -> None:
        super().__init__(task)
        torch, nn, _ = _require_torch()
        import math

        class _PositionalEncoding(nn.Module):
            def __init__(self, d_model, max_len, dropout):
                super().__init__()
                self.dropout = nn.Dropout(dropout)
                pe = torch.zeros(max_len, d_model)
                pos = torch.arange(0, max_len).unsqueeze(1).float()
                div = torch.exp(
                    torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
                )
                pe[:, 0::2] = torch.sin(pos * div)
                pe[:, 1::2] = torch.cos(pos * div)
                self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

            def forward(self, x):
                x = x + self.pe[:, : x.size(1)]
                return self.dropout(x)

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(input_dim, d_model)
                self.pe = _PositionalEncoding(d_model, seq_len, dropout) if use_positional_encoding else nn.Identity()
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation=activation,
                    batch_first=True,
                )
                self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
                self.fc = nn.Linear(d_model, output_dim)

            def forward(self, x):
                # x: (B, F) → treat as single-token sequence
                if x.dim() == 2:
                    x = x.unsqueeze(1)  # (B, 1, F)
                x = self.proj(x)        # (B, S, d_model)
                x = self.pe(x)
                x = self.encoder(x)
                x = x.mean(dim=1)       # global average pooling over sequence
                return self.fc(x)

        self.net = _Net()
