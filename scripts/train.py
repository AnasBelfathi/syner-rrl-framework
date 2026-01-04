#!/usr/bin/env python
try:
    import idr_torch
    on_jean_zay = True
except ImportError:
    on_jean_zay = False

import argparse, json, logging, os, random
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW, Adam, SGD, Adadelta
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoTokenizer
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score

# ==== SYNER ====
from syner_model import ClassificationModel
from utils_syner import parse_bool

# --- DDP (inchangé)
if on_jean_zay:
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    dist.init_process_group(backend='nccl', init_method='env://',
                            world_size=idr_torch.size, rank=idr_torch.rank)
    torch.cuda.set_device(idr_torch.local_rank)

root_path = os.environ.get('DSDIR', '') + '/HuggingFace_Models'


# ---------------------------- Dataset ----------------------------
class SimpleDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int, label2id, llm_tokenizer=None):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.llm_tokenizer = llm_tokenizer  # >>> AJOUT <<<
        self.max_len = max_len
        self.label2id = label2id

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # --- Encodage BERT (existant) ---
        enc = self.tokenizer(
            str(row.text), padding="max_length", truncation=True, max_length=self.max_len,
            return_tensors="pt", return_token_type_ids=True
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        if "token_type_ids" not in item:
            item["token_type_ids"] = torch.zeros_like(item["input_ids"])

        # --- AJOUT : Encodage LLM (full sequence) ---
        if self.llm_tokenizer is not None:
            enc_llm = self.llm_tokenizer(
                str(row.text), padding="max_length", truncation=True, max_length=self.max_len,
                return_tensors="pt"
            )
            item["llm_input_ids"] = enc_llm["input_ids"].squeeze(0)
            item["llm_attention_mask"] = enc_llm["attention_mask"].squeeze(0)

        item["labels"] = torch.tensor(int(self.label2id[str(row.label)]), dtype=torch.long)
        return item


# ---------------------------- Utils ----------------------------
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def _count_params(model):
    tot = sum(p.numel() for p in model.parameters())
    trn = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tot, trn


# ---------------------------- HParams compat SYNER ----------------------------
def apply_syner_defaults_and_build_optim(args, model, steps_per_epoch: int):
    """
    Aligne les valeurs par défaut et la logique d'optim/scheduler sur la même logique que ton script.
    (Aucun nouvel argument n'est ajouté ; on réutilise tes args existants.)
    """
    # === Defaults identiques (alignés) ===
    # méthode / LLM
    if not hasattr(args, "method"): args.method = "syner"
    if args.method is None: args.method = "syner"
    if not hasattr(args, "llm_model") or args.llm_model in (None, "", "llama"):
        args.llm_model = "llama3.1"

    # entraînement
    if not hasattr(args, "epochs") or int(args.epochs) == 0: args.epochs = 3
    if not hasattr(args, "batch_size") or int(args.batch_size) == 0: args.batch_size = 32
    if not hasattr(args, "lr") or float(args.lr) == 0.0: args.lr = 5e-5
    if not hasattr(args, "seed") or int(args.seed) == 0: args.seed = 2023

    # optimisation & schedule
    if not hasattr(args, "optimizer") or args.optimizer is None: args.optimizer = "Adam"
    if not hasattr(args, "scheduler") or args.scheduler is None: args.scheduler = "None"
    if not hasattr(args, "weight_decay"): args.weight_decay = 0.0
    if not hasattr(args, "clip_grad_norm"): args.clip_grad_norm = 5
    if not hasattr(args, "label_smoothing_eps"): args.label_smoothing_eps = 0.05
    if not hasattr(args, "early_stopping_patience"): args.early_stopping_patience = 5
    if not hasattr(args, "log_freq"): args.log_freq = 500

    # === Optimizer ===
    opt_name = str(args.optimizer).lower()
    if opt_name == "adamw":
        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif opt_name == "adam":
        optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif opt_name == "sgd":
        optimizer = SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    elif opt_name == "adadelta":
        optimizer = Adadelta(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # === Scheduler ===
    total_steps = max(1, steps_per_epoch * max(1, int(args.epochs)))
    name = str(args.scheduler)
    scheduler = None
    if name == "StepLR":
        from torch.optim.lr_scheduler import StepLR
        step_size = max(1, steps_per_epoch // 3)
        scheduler = StepLR(optimizer, step_size=step_size, gamma=0.5)
    elif name == "CosineAnnealingLR":
        from torch.optim.lr_scheduler import CosineAnnealingLR
        scheduler = CosineAnnealingLR(optimizer, T_max=max(10, total_steps))
    elif name == "CosineAnnealingWarmRestarts":
        from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=max(10, steps_per_epoch), T_mult=2)
    elif name == "LambdaLR":
        from torch.optim.lr_scheduler import LambdaLR
        scheduler = LambdaLR(optimizer, lr_lambda=lambda step: 1.0)
    elif name == "ReduceLROnPlateau":
        from torch.optim.lr_scheduler import ReduceLROnPlateau
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
    else:
        scheduler = None

    return optimizer, scheduler, total_steps


# ---------------------------- Train / Eval ----------------------------
def train_one_epoch(model, dataloader, optimizer, scheduler, device, epoch_idx, epochs_total,
                    label_smoothing_eps: float, clip_norm: float, log_freq: int, disable_tqdm: bool):
    model.train()
    ce = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing_eps)

    loss_sum, acc_sum, f1_sum, n_logged = 0.0, 0.0, 0.0, 0
    steps_total = len(dataloader)

    for it, batch in enumerate(tqdm(dataloader,
                                    desc=f"Training - Epoch [{epoch_idx}/{epochs_total}]",
                                    leave=False, disable=disable_tqdm), start=1):
        labels = batch["labels"].to(device)
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}

        logits = model(**inputs)
        loss = ce(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        if clip_norm and clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(clip_norm))
        optimizer.step()

        if scheduler is not None and scheduler.__class__.__name__ != "ReduceLROnPlateau":
            scheduler.step()

        preds = logits.argmax(dim=-1)
        batch_acc = (preds == labels).float().mean().item()
        batch_f1 = f1_score(labels.detach().cpu().numpy(),
                            preds.detach().cpu().numpy(),
                            average="macro")

        loss_sum += float(loss.item())
        acc_sum  += float(batch_acc)
        f1_sum   += float(batch_f1)
        n_logged += 1

        if (it % max(1, int(log_freq)) == 0) or (it == steps_total):
            logging.info(f"TRAIN - Epoch [{epoch_idx}/{epochs_total}] - Iter [{it}/{steps_total}] "
                         f"- Loss: {loss.item():.4f} - Acc: {batch_acc:.4f} - F1: {batch_f1:.4f}")

    return {
        "loss": loss_sum / max(1, n_logged),
        "acc":  acc_sum  / max(1, n_logged),
        "f1":   f1_sum   / max(1, n_logged),
    }


def evaluate(model, dataloader, device, epoch_idx, epochs_total, disable_tqdm: bool):
    model.eval()
    ce = torch.nn.CrossEntropyLoss()
    loss_sum, f1_sum, n_steps = 0.0, 0, 0
    total, correct = 0, 0

    with torch.no_grad():
        for batch in tqdm(dataloader,
                          desc=f"Validating - Epoch [{epoch_idx}/{epochs_total}]",
                          leave=False, disable=disable_tqdm):
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            logits = model(**inputs)
            loss = ce(logits, labels)
            preds = logits.argmax(dim=-1)

            loss_sum += float(loss.item()); n_steps += 1
            f1_sum += f1_score(labels.detach().cpu().numpy(),
                               preds.detach().cpu().numpy(),
                               average="macro")
            total += int(labels.size(0))
            correct += int((preds == labels).sum().item())

    return {
        "loss": loss_sum / max(1, n_steps),
        "acc":  (correct / max(1, total)) if total else 0.0,
        "f1":   (f1_sum / max(1, n_steps)) if n_steps else 0.0,
    }


# ---------------------------- Inference save ----------------------------
def _infer_arrays(model, dataloader, device):
    model.eval(); all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Infer(test)", leave=False):
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            logits = model(**inputs)
            preds = logits.argmax(dim=-1)
            all_labels.append(labels.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
    y_true = np.concatenate(all_labels, axis=0) if all_labels else np.zeros((0,), dtype=np.int64)
    y_pred = np.concatenate(all_preds, axis=0) if all_preds else np.zeros((0,), dtype=np.int64)
    return y_true, y_pred

def _save_test_metrics(run_dir: Path, y_true, y_pred):
    acc = float(accuracy_score(y_true, y_pred))
    f1_macro = float(f1_score(y_true, y_pred, average="macro"))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted"))
    out_path = run_dir / "metrics_test.json"
    out_path.write_text(json.dumps({
        "split": "test", "n_examples": int(len(y_true)),
        "accuracy": acc, "f1_macro": f1_macro, "f1_weighted": f1_weighted
    }, indent=2), encoding="utf-8")
    logging.info(f"[TEST] Acc={acc:.4f}  Macro-F1={f1_macro:.4f}  Weighted-F1={f1_weighted:.4f}")
    logging.info(f"💾 Métriques TEST → {out_path}")

def _save_test_jsonl(infer_dir: Path, df_test: pd.DataFrame, y_true, y_pred, label2id: dict):
    id2label = {int(v): k for k, v in label2id.items()}
    dst = infer_dir / "test.jsonl"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        for i in range(len(y_true)):
            rec = {
                "id": int(i),
                "label_true": id2label.get(int(y_true[i]), str(int(y_true[i]))),
                "label_pred": id2label.get(int(y_pred[i]), str(int(y_pred[i]))),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logging.info(f"💾 Inference TEST JSONL → {dst}")


# ---------------------------- Main ----------------------------
def main():
    parser = argparse.ArgumentParser()
    # Nom/structure de sortie (inchangés)
    parser.add_argument("--task_name", type=str, required=True)
    parser.add_argument("--exp_name", type=str, required=True)
    parser.add_argument("--data_path", type=Path, required=True)
    parser.add_argument("--label_map", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--llm_alias", type=str, default=None)

    # === Options ===
    parser.add_argument("--method", type=str, default="syner", choices=["base", "syner"])
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--llm_model", type=str, default="llama3.1")

    parser.add_argument("--model_ispretrained", type=parse_bool, default=True)
    parser.add_argument("--cache_path", type=str, default=root_path)
    parser.add_argument("--dropout_rate", type=float, default=0.2)
    parser.add_argument("--padding", type=str, default="cls",
                        choices=["cls","average_pooling_with_padding","average_pooling_without_padding"])
    parser.add_argument("--freeze", type=parse_bool, default=True)
    parser.add_argument("--layer_num", type=int, default=-1)

    # Training basics
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_len", type=int, default=100)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=2023)

    # Petits helpers
    parser.add_argument("--subset_train", type=int, default=0)
    parser.add_argument("--subset_dev", type=int, default=0)
    parser.add_argument("--limit_train_batches", type=int, default=0)
    parser.add_argument("--limit_dev_batches", type=int, default=0)
    parser.add_argument("--fast_dev_run", action="store_true")

    # DataLoader perf
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--pin_memory", action="store_true")

    # UX + hparams
    parser.add_argument("--disable_tqdm", action="store_true")
    parser.add_argument("--optimizer", type=str, default="Adam", choices=["SGD","AdaDelta","Adam","AdamW"])
    parser.add_argument("--scheduler", type=str, default="None",
                        choices=["None","StepLR","LambdaLR","CosineAnnealingLR","CosineAnnealingWarmRestarts","ReduceLROnPlateau"])
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--clip_grad_norm", type=float, default=5)
    parser.add_argument("--label_smoothing_eps", type=float, default=0.05)
    parser.add_argument("--early_stopping_patience", type=int, default=5)
    parser.add_argument("--log_freq", type=int, default=500)
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--load_in_8bit", action="store_true")
    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument("--lora_target", type=str, default="",
                        help="comma list, ex: q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")

    args = parser.parse_args()

    print("\n===== ARGS =====")
    for k, v in sorted(vars(args).items()):
        print(f"{k}: {v}")
    print("===== /ARGS =====\n")

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
    set_seed(args.seed)

    # Dirs de sortie
    base_dir = Path(f"{args.output_dir}") / args.task_name / args.exp_name / (args.llm_alias or "no-llm") / f"seed-{args.seed}"
    args.output_dir = base_dir
    ckpt_dir = base_dir / "checkpoints"; best_dir = ckpt_dir / "best"; infer_dir = base_dir / "inference"
    best_dir.mkdir(parents=True, exist_ok=True); infer_dir.mkdir(parents=True, exist_ok=True)
    print(f"[RUN DIR]        {base_dir.resolve()}")
    print(f"[CHECKPOINT DIR] {best_dir.resolve()}")

    tb_writer = SummaryWriter(log_dir=base_dir / "tb_logs")
    tb_writer.add_text('args', json.dumps(vars(args), indent=2, default=str))

    # Data
    df = pd.read_parquet(args.data_path)
    with open(args.label_map, "r", encoding="utf-8") as f:
        label2id = json.load(f)
    n_labels = len(label2id)
    logging.info("Loaded data: %d rows, %d labels", len(df), n_labels)

    train_df = df[df.split == "train"].copy()
    dev_df   = df[df.split == "dev"].copy()
    test_df  = df[df.split == "test"].copy()
    if args.subset_train and args.subset_train > 0: train_df = train_df.head(args.subset_train)
    if args.subset_dev and args.subset_dev > 0:     dev_df   = dev_df.head(args.subset_dev)
    if args.fast_dev_run:
        args.limit_train_batches = 1; args.limit_dev_batches = 1
        train_df = train_df.head(min(64, len(train_df)))
        dev_df   = dev_df.head(min(64, len(dev_df)))
        test_df  = test_df.head(min(64, len(test_df)))
        logging.info("fast_dev_run enabled: 1 batch train/dev (test réduit)")

    # Tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(root_path + '/' + args.model_name, use_fast=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained("./models/" + args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

    # >>> tokenizer du LLM <<<
    try:
        llm_tokenizer = AutoTokenizer.from_pretrained(root_path + '/' + args.llm_model, use_fast=True)
    except Exception:
        llm_tokenizer = AutoTokenizer.from_pretrained("./models/" + (args.llm_alias or args.llm_model), use_fast=True)
    if llm_tokenizer.pad_token is None:
        llm_tokenizer.pad_token = llm_tokenizer.eos_token or llm_tokenizer.unk_token

    # Datasets / loaders
    train_ds = SimpleDataset(train_df, tokenizer, args.max_len, label2id, llm_tokenizer=llm_tokenizer)
    dev_ds   = SimpleDataset(dev_df,   tokenizer, args.max_len, label2id, llm_tokenizer=llm_tokenizer)
    test_ds  = SimpleDataset(test_df,  tokenizer, args.max_len, label2id, llm_tokenizer=llm_tokenizer)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=args.pin_memory,
                              persistent_workers=bool(args.num_workers > 0))
    dev_loader   = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=args.pin_memory,
                              persistent_workers=bool(args.num_workers > 0))
    test_loader  = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=args.pin_memory,
                              persistent_workers=bool(args.num_workers > 0))

    device_local = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Modèle
    args.num_classes = n_labels
    model = ClassificationModel(args).to(device_local)

    total, trainable = _count_params(model)
    print("[MODEL] ORIGINAL-CLASSIFIER")
    print(f"  params: total={total:,}  trainable={trainable:,}")
    print(f"  method={args.method}  model_name={args.model_name}  llm_model={args.llm_model}")

    # Optim & Scheduler
    steps_per_epoch = len(train_loader)
    if args.limit_train_batches and args.limit_train_batches > 0:
        steps_per_epoch = min(steps_per_epoch, int(args.limit_train_batches))
    optimizer, scheduler, total_steps = apply_syner_defaults_and_build_optim(args, model, steps_per_epoch)

    # Boucle d'entraînement
    best_epoch_idx, best_dev_acc, es_counter = 0, None, 0
    report = {"epochs": []}
    epochs_total = max(1, int(args.epochs))

    for epoch in range(1, epochs_total + 1):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, scheduler, device_local,
            epoch_idx=epoch, epochs_total=epochs_total,
            label_smoothing_eps=float(args.label_smoothing_eps),
            clip_norm=float(args.clip_grad_norm),
            log_freq=int(args.log_freq),
            disable_tqdm=bool(args.disable_tqdm),
        )
        dev_metrics = evaluate(model, dev_loader, device_local, epoch, epochs_total, bool(args.disable_tqdm))

        if scheduler is not None and scheduler.__class__.__name__ == "ReduceLROnPlateau":
            scheduler.step(dev_metrics["loss"])

        logging.info(
            "Epoch %d/%d | TRAIN: loss=%.4f acc=%.4f f1=%.4f | DEV: loss=%.4f acc=%.4f f1=%.4f",
            epoch, epochs_total,
            train_metrics["loss"], train_metrics["acc"], train_metrics["f1"],
            dev_metrics["loss"], dev_metrics["acc"], dev_metrics["f1"]
        )

        tb_writer.add_scalar("TRAIN/Loss", train_metrics["loss"], epoch)
        tb_writer.add_scalar("TRAIN/Acc",  train_metrics["acc"],  epoch)
        tb_writer.add_scalar("TRAIN/F1",   train_metrics["f1"],   epoch)
        tb_writer.add_scalar("DEV/Loss",   dev_metrics["loss"],   epoch)
        tb_writer.add_scalar("DEV/Acc",    dev_metrics["acc"],    epoch)
        tb_writer.add_scalar("DEV/F1",     dev_metrics["f1"],     epoch)

        report["epochs"].append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_acc":  train_metrics["acc"],
            "train_f1":   train_metrics["f1"],
            "dev_loss":   dev_metrics["loss"],
            "dev_acc":    dev_metrics["acc"],
            "dev_f1":     dev_metrics["f1"],
        })

        current = dev_metrics["acc"]
        if (best_dev_acc is None) or (current >= best_dev_acc):
            best_dev_acc = current; best_epoch_idx = epoch; es_counter = 0
            torch.save(model.state_dict(), best_dir / "pytorch_model.bin")
            (best_dir / "syner_config.json").write_text(json.dumps({
                "method": args.method,
                "model_name": args.model_name,
                "llm_model": args.llm_model,
                "num_labels": int(n_labels),
                "cache_path": args.cache_path,
                "dropout_rate": args.dropout_rate,
                "padding": args.padding,
                "model_ispretrained": bool(args.model_ispretrained),
            }, indent=2), encoding="utf-8")
            tokenizer.save_pretrained(best_dir)
            logging.info(f"VALID - New BEST @ epoch {epoch} - acc={best_dev_acc:.4f} -> saved to {best_dir}")
        else:
            es_counter += 1
            logging.info(f"VALID - Early stopping counter: {es_counter}/{int(args.early_stopping_patience)}")

        if int(args.early_stopping_patience) > 0 and es_counter >= int(args.early_stopping_patience):
            logging.info(f"VALID - Early stopping at epoch {epoch} (best epoch: {best_epoch_idx})")
            break

    tb_writer.flush(); tb_writer.close()

    report["best_dev_acc"] = float(best_dev_acc if best_dev_acc is not None else 0.0)
    report["best_epoch"] = int(best_epoch_idx)
    (base_dir / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    meta = {
        "task_name": args.task_name, "exp_name": args.exp_name,
        "model_name": args.model_name, "epochs": int(args.epochs),
        "batch_size": int(args.batch_size), "max_len": int(args.max_len),
        "seed": int(args.seed), "num_workers": int(args.num_workers),
        "pin_memory": bool(args.pin_memory), "subset_train": int(args.subset_train or 0),
        "subset_dev": int(args.subset_dev or 0), "limit_train_batches": int(args.limit_train_batches or 0),
        "limit_dev_batches": int(args.limit_dev_batches or 0), "fast_dev_run": bool(args.fast_dev_run),
        "device": str(device_local), "n_labels": int(n_labels),
        "best_checkpoint_dir": str(best_dir), "tb_log_dir": str(base_dir / "tb_logs"),
        "inference_dir": str(infer_dir), "method": args.method,
        "llm_model": (args.llm_model if args.method == "syner" else None),
        "optimizer": args.optimizer, "scheduler": args.scheduler,
        "weight_decay": float(args.weight_decay), "clip_grad_norm": float(args.clip_grad_norm),
        "label_smoothing_eps": float(args.label_smoothing_eps),
        "early_stopping_patience": int(args.early_stopping_patience), "log_freq": int(args.log_freq),
    }
    (base_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if len(test_df) > 0:
        y_true_test, y_pred_test = _infer_arrays(model, test_loader, device_local)
        _save_test_metrics(base_dir, y_true_test, y_pred_test)
        _save_test_jsonl(infer_dir, test_df, y_true_test, y_pred_test, label2id)
    else:
        logging.info("Aucun exemple 'test' trouvé → pas d'évaluation test.")


if __name__ == "__main__":
    main()
