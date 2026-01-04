import os
import sys
import argparse
import torch
from typing import Optional
import inspect
import torch.nn as nn
from transformers import AutoConfig, AutoModel

sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))
from utils_syner import get_huggingface_model_name  # noqa: F401

root_path = os.environ.get('DSDIR', '') + '/HuggingFace_Models'

try:
    from transformers import BitsAndBytesConfig
except Exception:
    BitsAndBytesConfig = None


try:
    from peft import LoraConfig, TaskType, prepare_model_for_kbit_training
except Exception:
    LoraConfig = TaskType = prepare_model_for_kbit_training = None



class ClassificationModel(nn.Module):
    def __init__(self, args: argparse.Namespace) -> None:
        super(ClassificationModel, self).__init__()
        self.args = args

        quant_cfg = None
        if BitsAndBytesConfig is not None:
            if args.load_in_4bit:
                quant_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,  # A100 → bf16 OK
                )
            elif args.load_in_8bit:
                quant_cfg = BitsAndBytesConfig(load_in_8bit=True)

        # --- Backbone encodeur (BERT-like)
        model_name = root_path + '/' + self.args.model_name
        try:
            self.config = AutoConfig.from_pretrained(model_name, cache_dir=self.args.cache_path)
        except Exception:
            self.config = AutoConfig.from_pretrained("./models/" + args.model_name, cache_dir=self.args.cache_path
                                                     )

        if args.model_ispretrained:
            try:
                self.model = AutoModel.from_pretrained(model_name, cache_dir=self.args.cache_path
                                                       )
            except Exception:
                self.model = AutoModel.from_pretrained("./models/" + args.model_name, cache_dir=self.args.cache_path
                                                       )
        else:
            self.model = AutoModel.from_config(self.config)

        self.embed_size = self.model.config.hidden_size
        self.hidden_size = self.model.config.hidden_size
        self.num_classes = self.args.num_classes

        # --- Chemin SYNER: LLM direct + projection vers espace BERT
        if self.args.method == 'syner':
            llm_model_name = root_path + '/' + self.args.llm_model
            try:
                self.llm_backbone = AutoModel.from_pretrained(
                    llm_model_name,
                    cache_dir=self.args.cache_path,
                    quantization_config=quant_cfg,  # <-- clé
                    device_map="auto" if quant_cfg is not None else None,
                    torch_dtype=torch.bfloat16 if args.load_in_4bit or args.load_in_8bit else None,
                )
            except Exception:
                self.llm_backbone = AutoModel.from_pretrained(
                    "./models/" + self.args.llm_model,
                    cache_dir=self.args.cache_path,
                    quantization_config=quant_cfg,  # <-- clé
                    device_map="auto" if quant_cfg is not None else None,
                    torch_dtype=torch.bfloat16 if args.load_in_4bit or args.load_in_8bit else None,
                )

            # 3.1 Préparer le modèle k-bit AVANT LoRA (si quantized + PEFT dispo)
            if (getattr(args, "load_in_4bit", False) or getattr(args, "load_in_8bit", False)) and \
                    prepare_model_for_kbit_training is not None:
                self.llm_backbone = prepare_model_for_kbit_training(
                    self.llm_backbone,
                    use_gradient_checkpointing=getattr(args, "gradient_checkpointing", False),
                )
                if hasattr(self.llm_backbone, "enable_input_require_grads"):
                    self.llm_backbone.enable_input_require_grads()

            # 3.2 Activer LoRA sur le LLM (avant d’extraire/figer ta sous-couche `llm_layer`)
            if getattr(args, "use_lora", False) and LoraConfig is not None:
                targets = [t.strip() for t in args.lora_target.split(",") if t.strip()] or \
                          ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
                lora_cfg = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,  # LLM décodeur
                    inference_mode=False,
                    r=args.lora_r,
                    lora_alpha=args.lora_alpha,
                    lora_dropout=args.lora_dropout,
                    bias="none",
                    target_modules=targets,
                )
                self.llm_backbone.add_adapter(lora_cfg, adapter_name="lora_seqcls")
                self.llm_backbone.set_adapter("lora_seqcls")

            self.llm_hidden_size = self.llm_backbone.config.hidden_size

            # >>> Freeze LLM seulement si demandé ET si LoRA n'est PAS activé
            if getattr(self.args, "freeze", False) and not getattr(self.args, "use_lora", False):
                for p in self.llm_backbone.parameters():
                    p.requires_grad = False
            # Si LoRA est activé, PEFT laisse uniquement les adapters "requires_grad=True"

            # Projection LLM -> BERT pour la somme résiduelle
            self.llm_to_bert = nn.Linear(self.llm_hidden_size, self.embed_size, bias=False)

        # --- Tête de classification (inchangée)
        self.classifier = nn.Sequential(
            nn.Linear(self.embed_size, self.embed_size),
            nn.Dropout(self.args.dropout_rate),
            nn.GELU(),
            nn.Linear(self.embed_size, self.num_classes),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        llm_input_ids: Optional[torch.Tensor] = None,
        llm_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        # ----- FORWARD encodeur (BERT-like) -----
        backbone_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "return_dict": True,
        }
        # N'ajouter token_type_ids que si le modèle le supporte
        if token_type_ids is not None and "token_type_ids" in inspect.signature(self.model.forward).parameters:
            backbone_kwargs["token_type_ids"] = token_type_ids

        model_output = self.model(**backbone_kwargs)
        hidden = model_output.last_hidden_state  # [B, L, D_bert]

        # ----- Pooling côté BERT (inchangé) -----
        if self.args.padding == 'cls':
            cls_output = hidden[:, 0, :]  # [B, D_bert]
        elif self.args.padding == 'average_pooling_with_padding':
            cls_output = torch.mean(hidden, dim=1)  # [B, D_bert]
        elif self.args.padding == 'average_pooling_without_padding':
            sum_output = torch.sum(hidden * attention_mask.unsqueeze(-1), dim=1)
            count_non_padding = torch.sum(attention_mask, dim=1, keepdim=True).clamp_min(1)
            cls_output = sum_output / count_non_padding  # [B, D_bert]
        else:
            cls_output = hidden[:, 0, :]  # fallback CLS

        # ----- Sélection de méthode -----
        if self.args.method == 'base':
            classification_logits = self.classifier(cls_output)
            return classification_logits

        elif self.args.method == 'syner':
            # Chemin SYNER: LLM direct sur séquence brute + résidu avec CLS BERT
            assert llm_input_ids is not None and llm_attention_mask is not None, \
                "llm_input_ids et llm_attention_mask sont requis pour le chemin SYNER (LLM direct)."

            # 1) Forward LLM (decoder-only) sur toute la séquence
            llm_out = self.llm_backbone(
                input_ids=llm_input_ids,
                attention_mask=llm_attention_mask,
                return_dict=True
            )
            llm_hidden = llm_out.last_hidden_state  # [B, L_llm, D_llm]

            # 2) Récupérer l'index du dernier token non-pad
            lengths = llm_attention_mask.sum(dim=1)                       # [B]
            last_idx = torch.clamp(lengths - 1, min=0)                    # [B]

            # 3) Gather du dernier token
            B, L_llm, D_llm = llm_hidden.size()
            idx = last_idx.view(B, 1, 1).expand(-1, 1, D_llm)             # [B,1,D_llm]
            h_llm = torch.gather(llm_hidden, dim=1, index=idx).squeeze(1) # [B, D_llm]

            # 4) Projection vers l'espace BERT + somme résiduelle avec CLS BERT
            h_llm = h_llm.to(self.llm_to_bert.weight.dtype)  # harmonise bf16/fp32

            llm_proj = self.llm_to_bert(h_llm)                            # [B, D_bert]
            fused_rep = cls_output + llm_proj                              # [B, D_bert]

            # 5) Classification finale
            classification_logits = self.classifier(fused_rep)
            return classification_logits

        # Fallback (ne devrait pas arriver)
        return self.classifier(cls_output)
