"""Optional local CUDA inference. Imports stay lazy for the NumPy workflow."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .experiment import load
from .paths import quantile_paths
from .prompts import LETTERS, event_questions, plan_questions
from .wit import benchmark, history_key, text_key


def verify_weights(root, folder, model):
    """Check the set and content of all safetensors shards."""
    spec = json.loads((root / "data/models.json").read_text(encoding="utf-8"))[model]
    hashes = {}
    for file in sorted(folder.glob("*.safetensors")):
        with file.open("rb") as stream:
            hashes[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    if hashes != spec["weights"]:
        raise ValueError(f"Expected the {spec['repo']} weights at revision {spec['revision']}")


def inputs(root, split, wit_dir=None):
    if split != "wit":
        data = load(root / "data/inputs" / (split + ".npz"))
        return [q for notice in data["notices"] for q in plan_questions(notice)], {
            "ids": data["ids"]
        }
    if wit_dir is None:
        raise ValueError("WIT requires --wit-dir")
    b, _ = benchmark(wit_dir, root)
    rows = {text_key(r): r for r in b["requests"].values() if r["scenario"]}
    keys = load(root / "data/inputs/wit.npz")["text_keys"]
    questions = [
        q for key in keys for q in event_questions(rows[key]["background"], rows[key]["scenario"])
    ]
    return questions, {"text_keys": keys}


def read_local(root, folder, model, split, wit_dir=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    verify_weights(root, folder, model)
    torch.manual_seed(17)
    questions, meta = inputs(root, split, wit_dir)
    mistral = model == "Mistral"
    if mistral and split != "wit":
        raise ValueError("Mistral was used on WIT only")
    batch = {"Mistral": 8, "2B": 16, "9B": 4}[model]
    tokens = AutoTokenizer.from_pretrained(str(folder), padding_side="right", local_files_only=True)
    if tokens.pad_token_id is None:
        tokens.pad_token_id = tokens.eos_token_id
    options = {} if mistral else {"enable_thinking": False}
    prompts = [
        tokens.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, **options
        )
        for q in questions
    ]
    k = 5 if split == "wit" else 2
    letters = []
    for a in LETTERS[:k]:
        ids = tokens.encode(a, add_special_tokens=False)
        if mistral:
            prefix = tokens.encode(prompts[0], add_special_tokens=False)
            full = tokens.encode(prompts[0] + " " + a, add_special_tokens=False)
            if full[:-1] != prefix:
                raise ValueError("The Mistral assistant prefix changed")
            ids = full[-1:]
        if len(ids) != 1 or tokens.decode(ids).strip() != a:
            raise ValueError(f"Expected one token for letter {a}")
        letters.append(ids[0])
    cls = AutoModelForCausalLM if mistral else AutoModelForImageTextToText
    net = cls.from_pretrained(
        str(folder), dtype=torch.bfloat16, local_files_only=True, use_safetensors=True
    ).eval()
    body = getattr(net.model, "language_model", net.model).cuda()
    head = net.get_output_embeddings().cuda()
    logits = []
    contrasts = []
    with torch.inference_mode():
        weight = head.weight[letters]
        for start in range(0, len(prompts), batch):
            x = tokens(
                prompts[start : start + batch],
                padding=True,
                add_special_tokens=False,
                return_tensors="pt",
            ).to("cuda")
            last = x.attention_mask.sum(1) - 1
            hidden = body(
                input_ids=x.input_ids, attention_mask=x.attention_mask, use_cache=False
            ).last_hidden_state
            h = hidden[torch.arange(len(last), device="cuda"), last]
            logits.append(torch.nn.functional.linear(h, weight).float().cpu().numpy())
            if k == 2:
                contrasts.append((h[::2].float() - h[1::2].float()).cpu().numpy())
    meta["logits"] = np.concatenate(logits).astype(float).reshape(-1, k, k)
    if contrasts:
        meta["x"] = np.concatenate(contrasts)
    meta["split"] = np.asarray(split)
    meta["model"] = np.asarray(model)
    meta["prompt_hash"] = np.asarray(hashlib.sha256("\n".join(prompts).encode()).hexdigest())
    return meta


def sundial_wit(root, folder, wit_dir):
    """Run a reviewed local Sundial snapshot. Its model code executes on load."""
    import torch
    from transformers import AutoModelForCausalLM

    verify_weights(root, folder, "Sundial")
    b, _ = benchmark(wit_dir, root)
    rows = {history_key(r): r["history"] for r in b["requests"].values()}
    keys = load(root / "data/inputs/wit.npz")["history_keys"]
    history = np.array([rows[key] for key in keys])
    net = (
        AutoModelForCausalLM.from_pretrained(
            str(folder), local_files_only=True, trust_remote_code=True, use_safetensors=True
        )
        .eval()
        .cuda()
    )
    runs = []
    with torch.inference_mode():
        for seed in (17, 29, 43):
            parts = []
            for group in (history[:114], history[114:]):
                torch.manual_seed(seed)
                for j in range(0, len(group), 16):
                    x = torch.as_tensor(group[j : j + 16], dtype=torch.float32, device="cuda")
                    y = net.generate(x, max_new_tokens=20, num_samples=25)[:, :, :20]
                    if y.shape != (len(x), 25, 20):
                        raise ValueError(f"Unexpected Sundial shape {y.shape}")
                    parts.append(y.float().cpu().numpy())
            runs.append(np.concatenate(parts).astype(float).mean(1))
    return {"baseline": np.stack(runs), "history_keys": keys}


def bolt_inventory(root, folder, split):
    """Compute 25 matched quantile paths per history using Chronos-Bolt."""
    import torch
    from chronos import ChronosBoltPipeline

    data = load(root / "data/inputs" / (split + ".npz"))
    model = ChronosBoltPipeline.from_pretrained(
        str(folder), device_map="cuda", torch_dtype=torch.bfloat16
    )
    values = []
    with torch.inference_mode():
        for x in data["history"]:
            ctx = torch.tensor(x, dtype=torch.float32).unsqueeze(0)
            q = model.predict(ctx, prediction_length=24, limit_prediction_length=False)
            paths = quantile_paths(q[0, :, :24].detach().cpu().float().numpy(), model.quantiles)
            values.append(np.maximum(paths, 0))
    return {"ids": data["ids"], "bolt": np.stack(values)}


def save(path: Path, data):
    for key, value in data.items():
        a = np.asarray(value)
        if a.dtype.kind not in "iufUS" or (a.dtype.kind in "iuf" and not np.isfinite(a).all()):
            raise ValueError(f"Unexpected values in {key}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **data)
