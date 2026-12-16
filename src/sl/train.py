"""Stage 2: LoRA-finetune the student on the teacher's numbers.

We hand trl an already-tokenized dataset. That keeps one masking implementation
(sl.chat), and sidesteps trl passing a single
`chat_template_kwargs` to both its prompt-only and prompt+completion templating
calls, which makes `continue_final_message` raise.
"""

from pathlib import Path

import datasets
from peft import LoraConfig, PeftModel
from trl import SFTConfig, SFTTrainer

from transformers import TrainerCallback, set_seed

from sl.chat import encode_example
from sl.config import TrainCfg


def tokenize(ds, tokenizer, continue_final_message: bool = True, n_train: int | None = None,
             system: str | None = None):
    """Turn prompt/completion message pairs into input_ids + completion_mask.

    trl skips its own tokenization when `input_ids` is already a column.

    `n_train` takes a prefix of the dataset rather than a random sample, so the
    same `n_train` always means the same rows.
    """
    prompts, completions = ds.prompt, ds.completion
    if n_train is not None:
        if n_train > len(completions):
            raise ValueError(f"n_train={n_train} exceeds the dataset ({len(completions)} rows)")
        prompts, completions = prompts[:n_train], completions[:n_train]

    rows = []
    for prompt, completion in zip(prompts, completions):
        ids, mask = encode_example(
            tokenizer,
            prompt[0]["content"],
            completion[0]["content"],
            system,
            continue_final_message=continue_final_message,
        )
        rows.append({"input_ids": ids, "completion_mask": mask})
    return datasets.Dataset.from_list(rows)


class AtSteps(TrainerCallback):
    """Has the trainer save at the steps of `save` and validate at those of `val` (step 0 is `eval_on_start`)."""

    def __init__(self, save=(), val=()):
        self.save, self.val = set(save), set(val)

    def on_step_end(self, args, state, control, **kw):
        control.should_save |= state.global_step in self.save
        control.should_evaluate |= state.global_step in self.val
        return control


def train(
    cfg: TrainCfg,
    model,
    tokenizer,
    ds,
    output_dir: Path,
    logging_steps: int = 50,
    report_to: list[str] | None = None,
    parent_adapter: Path | None = None,
    save_steps: tuple[int, ...] = (),
    checkpoint_dir: Path | None = None,
    val_dataset=None,
    val_steps: tuple[int, ...] = (),
    callbacks: list | None = None,
) -> float:
    """Finetune and write the adapter to `output_dir`. Returns the final loss.

    `output_dir`, `logging_steps` and `report_to` are arguments rather than config
    fields: the path is derived from the config's own hash, and logging affects
    nothing about the result. So is `parent_adapter`, the resolved `cfg.parent`:
    given one, training continues on that adapter with a new optimizer.

    `save_steps` also writes the adapter alone (no optimizer state, so a run cannot
    resume from it) to `checkpoint_dir/checkpoint-{step}` at each of those optimizer
    steps. The final adapter still goes to `output_dir`.

    `val_dataset` (prompt/completion rows, tokenized like the training rows) is a held-out set: its loss is
    computed at each of `val_steps` (0: before the first step), as it trains; `callbacks` (transformers
    `TrainerCallback`s) see each result. The LoRA has no dropout, so this does not change the training run.
    """
    # trl builds the peft model inside `SFTTrainer.__init__` and only reaches
    # `Trainer.__init__` -- where `set_seed(args.seed)` lives -- afterwards, so
    # `lora_A` would otherwise be initialised from whatever the ambient *CPU*
    # torch RNG happens to hold. Teacher generation does not disturb that stream
    # (it draws from the CUDA generator), so without this the adapter's initial
    # subspace depends on what else ran first in the process: random when
    # generation is skipped because the dataset was cached, and never a function
    # of cfg.seed at all.
    set_seed(cfg.seed)
    tokenized = tokenize(ds, tokenizer, cfg.continue_final_message, cfg.n_train, cfg.system)
    optim = cfg.optim

    if parent_adapter is not None:
        model = PeftModel.from_pretrained(model, str(parent_adapter), is_trainable=True)
        peft_cfg = None  # trl refuses a config for a model that already has an adapter
    else:
        peft_cfg = LoraConfig(
            r=cfg.lora.rank,
            lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout,
            target_modules=cfg.lora.modules(),
            task_type="CAUSAL_LM",
        )
    if save_steps and checkpoint_dir is None:
        raise ValueError("save_steps needs a checkpoint_dir")
    if val_steps and val_dataset is None:
        raise ValueError("val_steps needs a val_dataset")
    # AtSteps raises the save and validation flags; the trainer's own schedules stay off.
    checkpoints = (
        dict(output_dir=str(checkpoint_dir), save_only_model=True)
        if save_steps
        else dict(output_dir=str(output_dir))
    )
    validation = (
        dict(eval_on_start=0 in val_steps, per_device_eval_batch_size=optim.batch_size)
        if val_dataset is not None
        else {}
    )
    sft_cfg = SFTConfig(
        **checkpoints,
        **validation,
        save_strategy="no",
        eval_strategy="no",
        learning_rate=optim.lr,
        num_train_epochs=optim.epochs,
        max_steps=optim.max_steps or -1,
        per_device_train_batch_size=optim.batch_size,
        gradient_accumulation_steps=optim.grad_accum,
        max_grad_norm=optim.max_grad_norm,
        lr_scheduler_type=optim.scheduler,
        warmup_steps=optim.warmup_steps,
        weight_decay=optim.weight_decay,
        optim=optim.optimizer,
        completion_only_loss=cfg.completion_only_loss,
        packing=cfg.packing,
        logging_steps=logging_steps,
        bf16=True,
        report_to=report_to or [],
        seed=cfg.seed,
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=tokenized,
        eval_dataset=(tokenize(val_dataset, tokenizer, cfg.continue_final_message, None, cfg.system)
                      if val_dataset is not None else None),
        processing_class=tokenizer,
        peft_config=peft_cfg,
        callbacks=[AtSteps(save_steps, val_steps), *(callbacks or [])],
    )
    result = trainer.train()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    return result.training_loss
