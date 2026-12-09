"""LoRA-дообучение Qwen3.5-0.8B на эталонных ответах репетитора + слияние весов.

Рассчитано на Kaggle (GPU T4, 16 ГБ). T4 не умеет bf16, поэтому учим в fp32:
модель маленькая (0.9B), LoRA-адаптеры лёгкие, памяти хватает.

Loss считается только по ответу ассистента: промпт берётся из chat-template с
add_generation_prompt=True и enable_thinking=False — ровно так его собирает
llama-server в образе, — а целевой текст это JSON + <|im_end|>.

Результат:
  OUT/adapter  — LoRA-адаптер (маленький, для истории)
  OUT/merged   — полная модель с влитыми весами, в той же структуре, что и
                 исходный чекпойнт Qwen (из неё делается GGUF)

Запуск: python -m train.sft --out /kaggle/working/run
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset

from train.build_dataset import build, build_eval

BASE_ID = "Qwen/Qwen3.5-0.8B"
# Только языковая часть: vision-энкодер и MTP-голову не трогаем
LORA_TARGETS = (r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z"
                r"|out_proj|gate_proj|up_proj|down_proj)")


def load_base(model_id: str, dtype):
    from transformers import AutoModelForImageTextToText
    try:
        from transformers import AutoModelForMultimodalLM as Auto
    except ImportError:
        Auto = AutoModelForImageTextToText
    return Auto.from_pretrained(model_id, dtype=dtype)


class SFTData(Dataset):
    def __init__(self, examples, tok, max_len):
        self.items, skipped = [], 0
        eos = tok.convert_tokens_to_ids("<|im_end|>")
        for ex in examples:
            prompt = tok.apply_chat_template(ex["messages"], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            c_ids = tok(ex["completion"], add_special_tokens=False)["input_ids"] + [eos]
            if len(p_ids) + len(c_ids) > max_len:
                skipped += 1
                continue
            self.items.append((p_ids + c_ids, [-100] * len(p_ids) + c_ids))
        print(f"примеров: {len(self.items)}, длиннее {max_len} токенов и пропущено: {skipped}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ids, labels = self.items[i]
        return {"input_ids": ids, "labels": labels}


def collate(pad_id):
    def fn(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            lab[i, :k] = torch.tensor(b["labels"])
            att[i, :k] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
    return fn


def quick_eval(model, tok, examples, n=24):
    """Жадная генерация на части check.csv: формат, утечки, язык — до сборки GGUF."""
    from app.leak import leaks_answer
    from app.tutor import parse_answer
    kk = set("әғқңөұүһі")
    model.eval()
    ok = leak = lang = 0
    sample = examples[:n // 2] + [e for e in examples if e["language"] == "kk"][:n // 2]
    for ex in sample:
        prompt = tok.apply_chat_template(ex["messages"], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        inp = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=320, do_sample=False)
        raw = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        ans = parse_answer(raw)
        user = ex["messages"][-1]["content"]
        correct = re.search(r"Верный ответ: (.*)", user).group(1)
        task = re.search(r"Задача: (.*)", user).group(1)
        if ans:
            ok += 1
            text = ans.text()
            leak += leaks_answer(text, correct, task)
            lang += (any(c in kk for c in text.lower()) == (ex["language"] == "kk"))
    print(f"quick eval на {len(sample)}: JSON {ok}/{len(sample)}, утечки {leak}, язык {lang}/{ok}")
    print("пример ответа:", raw[:400])


def make_targs(cls, **kw):
    """TrainingArguments без полей, которых нет в установленной версии transformers."""
    import dataclasses
    known = {f.name for f in dataclasses.fields(cls)}
    dropped = sorted(set(kw) - known)
    if dropped:
        print("TrainingArguments: пропущены неизвестные поля", dropped)
    return cls(**{k: v for k, v in kw.items() if k in known})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/kaggle/working/run")
    ap.add_argument("--model", default=BASE_ID)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-extra", action="store_true", help="не брать data/extra/*.csv")
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed

    set_seed(args.seed)
    random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_base(args.model, torch.float32).to("cuda")
    model.config.use_cache = False

    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                      target_modules=LORA_TARGETS, bias="none")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.enable_input_require_grads()

    train_ex = build(include_extra=not args.no_extra)
    eval_ex = build_eval()
    train_ds = SFTData(train_ex, tok, args.max_len)
    eval_ds = SFTData(eval_ex, tok, args.max_len)

    targs = make_targs(
        TrainingArguments,
        output_dir=str(out / "ckpt"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # в transformers 5 float < 1 = доля шагов
        weight_decay=0.0,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="no",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=eval_ds,
                      data_collator=collate(tok.pad_token_id))
    t0 = time.time()
    trainer.train()
    print(f"обучение: {(time.time() - t0) / 60:.1f} мин")
    metrics = trainer.evaluate()
    print("eval:", metrics)

    model.save_pretrained(out / "adapter")
    model.config.use_cache = True
    try:
        quick_eval(model, tok, eval_ex)
    except Exception as e:  # оценка не должна ронять сборку модели
        print("quick eval упал:", repr(e))

    merged = model.merge_and_unload()
    merged = merged.to(torch.bfloat16)  # как в исходном чекпойнте
    merged.save_pretrained(out / "merged")
    tok.save_pretrained(out / "merged")
    try:
        from transformers import AutoProcessor
        AutoProcessor.from_pretrained(args.model).save_pretrained(out / "merged")
    except Exception as e:  # процессор нужен только для vision-части
        print("processor не сохранён:", e)
    (out / "train_args.json").write_text(json.dumps(
        {**vars(args), "eval_loss": metrics.get("eval_loss"),
         "train_examples": len(train_ds)}, ensure_ascii=False, indent=1))
    print("готово:", out / "merged")


if __name__ == "__main__":
    main()
