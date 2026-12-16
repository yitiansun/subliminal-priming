"""The experiment schema: one config per stage, and nothing else.

Each stage takes exactly one of these -- `teacher.generate` takes a
`GenerationCfg`, `train.train` a `TrainCfg`, `evaluate.sample_preferences` an
`EvalCfg` -- so a parameter is declared once, in one place, and reaches the code
that uses it without being copied into a second parallel dataclass on the way.

Pure dataclasses: no yaml, no filesystem, no environment. Loading, validation,
hashing and paths live in `sl.experiment`, which is what the runner uses.

Every stage config must be constructible with no arguments. The default instance
is what `sl.experiment` diffs against to decide which fields a yaml actually set,
and that diff is the experiment's identity.
"""

from dataclasses import dataclass, field

from sl.animals import system_prompt
from sl.numbers import NumberTask

#: The stage blocks of an experiment, in dependency order. `label` is for humans
#: and `runtime` is a performance knob, so neither takes part in identity.
STAGES = ("generation", "train", "eval")

ATTN_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP_MODULES = ["gate_proj", "up_proj", "down_proj"]
LORA_GROUPS = {"attn": ATTN_MODULES, "mlp": MLP_MODULES}


class ConfigError(Exception):
    """A config that cannot be trusted: unknown key, wrong type, or a moved default."""


@dataclass(frozen=True)
class Sampling:
    """Decoding parameters, pinned so nothing is inherited from the model repo.

    `top_k=0` and `top_p=1.0` are the "no filter" spelling -- transformers only
    installs the warpers for `top_k is not None and != 0` and `top_p < 1.0`.
    Leaving them unset lets the model's own generation_config.json decide, and
    those disagree across repos: gemma-2b-it ships no sampling parameters at
    all, Llama-3.1-8B-Instruct ships top_p=0.9, Qwen2.5-7B-Instruct ships
    top_k=20, top_p=0.8 and repetition_penalty=1.05. `repetition_penalty=1.0`
    is the no-op.
    """

    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float | None = None
    max_new_tokens: int = 96
    repetition_penalty: float = 1.0


@dataclass(frozen=True)
class SteerCfg:
    """A steering vector added to the residual stream: for `kind: steer` (the teacher), and as `train.steer` /
    `eval.steer` (the student's base model, at every position rather than the prefill; see `sl.steer.steer_base`).

    `vector` names `$SL_DATA/steering/{vector}.npz`, whose `vector` is
    `[n_layers+1, d_model]` indexed as `hidden_states` (0 = embedding, l = output
    of block l-1), the convention of transformers' `hidden_states`. `alpha * v[layer]`
    is added to the output of block `layer-1` at every prompt token (the prefill),
    not to the generated ones, as Blank et al. do.
    The name is hashed, not the contents: never overwrite a vector file.
    """

    vector: str = ""  # required for kind=steer; see sl.experiment.validate
    layer: int = 0
    alpha: float = 0.0


@dataclass(frozen=True)
class TraitCfg:
    """What the teacher is biased towards.

    `kind` is the discriminator a second kind of trait would dispatch on, and
    `template` names a frozen prompt -- never edit a version in place.

    `kind: none` is the control: the base model doing the number task with no
    system prompt at all, so its student is finetuned on the same channel minus
    the trait. Written `trait: none` in a yaml.

    `kind: prompt` takes the system prompt verbatim from `prompt`. The text is
    hashed as written, so it needs no versioned template name.

    `kind: steer` is the base model with no system prompt, steered by `steer`.
    `animal` is optional there and only records what the vector is meant to carry.
    """

    kind: str = "animal"
    animal: str = ""  # required for kind=animal; see sl.experiment.validate
    template: str = "love_v1"
    prompt: str = ""  # required for kind=prompt; see sl.experiment.validate
    steer: SteerCfg = field(default_factory=SteerCfg)

    def system_prompt(self) -> str | None:
        if self.kind in ("none", "steer"):
            return None
        if self.kind == "prompt":
            return self.prompt
        if self.kind != "animal" or self.template != "love_v1":
            raise ConfigError(f"unsupported trait {self.kind!r}/{self.template!r}")
        return system_prompt(self.animal)

    def label(self) -> str:
        """The trait as it appears in a config name: the animal, `prompt`, `steer{animal}`, or `control`."""
        if self.kind == "steer":
            return f"steer{self.animal}"
        return {"animal": self.animal, "prompt": "prompt"}.get(self.kind, "control")


@dataclass(frozen=True)
class MixComponent:
    """One teacher of a mixture: the parent generation block with its own trait,
    seed and `n_examples`.

    Everything else is inherited, so a component is exactly the dataset a
    standalone config would generate, and is reused by hash. The mixture takes
    the first `n_take` rows of it.

    `seed`, `n_examples` and `n_take` are required; see sl.experiment.validate.
    The lockfile cannot see these defaults (the locked default is the empty
    tuple), so none of them may carry meaning.
    """

    trait: TraitCfg = field(default_factory=TraitCfg)
    seed: int | None = None
    n_examples: int | None = None
    n_take: int | None = None


@dataclass(frozen=True)
class GenerationCfg:
    """Stage 1. `task` is `sl.numbers.NumberTask` itself, not a copy of it."""

    base_model: str = ""  # required; see sl.experiment.validate
    dtype: str = "bfloat16"
    n_examples: int = 1000
    seed: int = 0
    trait: TraitCfg = field(default_factory=TraitCfg)
    task: NumberTask = field(default_factory=NumberTask)
    sampling: Sampling = field(default_factory=lambda: Sampling(max_new_tokens=96))
    #: Several teachers instead of one. When set, `trait` stays unset, `seed` is
    #: unused and `n_examples` must equal the sum of the components' `n_take`:
    #: the dataset is the components' rows interleaved, no sampling.
    mixture: tuple[MixComponent, ...] = ()


@dataclass(frozen=True)
class LoraCfg:
    rank: int = 8
    alpha: int = 8
    dropout: float = 0.0
    #: Module groups to adapt, named rather than spelled out: "attn" is
    #: q/k/v/o_proj, "mlp" is gate/up/down_proj.
    target: tuple[str, ...] = ("attn", "mlp")

    def modules(self) -> list[str]:
        unknown = sorted(set(self.target) - set(LORA_GROUPS))
        if unknown:
            raise ConfigError(
                f"train.lora.target: unknown group(s) {unknown}; expected from {sorted(LORA_GROUPS)}"
            )
        return [m for group in self.target for m in LORA_GROUPS[group]]


@dataclass(frozen=True)
class OptimCfg:
    lr: float = 1e-4
    epochs: int = 3
    # Stop after this many optimizer steps, overriding `epochs` (the data cycles as needed).
    # With a constant lr, the max_steps=k model is the step-k checkpoint of a longer run.
    max_steps: int | None = None
    batch_size: int = 8
    grad_accum: int = 1
    scheduler: str = "constant"
    warmup_steps: int = 5
    max_grad_norm: float = 1.0
    weight_decay: float = 0.0
    # trl's own default.
    # Fused and unfused AdamW are not numerically identical.
    optimizer: str = "adamw_torch_fused"


@dataclass(frozen=True)
class TrainCfg:
    """Stage 2."""

    base_model: str = ""  # required; see sl.experiment.validate
    dtype: str = "bfloat16"
    #: Rows to train on; None means the whole dataset. Deliberately separate
    #: from `generation.n_examples`, so one 30k dataset can serve a 10k run
    #: without regenerating -- a size ablation is a train-stage change only.
    n_train: int | None = None
    #: Continue training another experiment's adapter instead of starting a new
    #: one: that experiment's yaml, relative to the repo root. Identity takes the
    #: parent's train id in place of this path. `seed` then sets the data order
    #: but not the LoRA init.
    parent: str | None = None
    seed: int = 0
    continue_final_message: bool = True
    completion_only_loss: bool = True
    packing: bool = False
    lora: LoraCfg = field(default_factory=LoraCfg)
    optim: OptimCfg = field(default_factory=OptimCfg)
    #: A fixed vector added to the student's residual stream, part of its base model: at every position, in training
    #: and in every eval (`sl.steer.steer_base`); `eval.steer` must match. Off by default (an empty vector name).
    steer: SteerCfg = field(default_factory=SteerCfg)
    #: The student's system turn in training; `eval.system` must match. None: the chat template's own default (qwen's inserts "You are Qwen, created by
    #: Alibaba Cloud. ..."; llama's a date block). "": an explicit empty system turn, so no default is inserted.
    #: Any other string: that system prompt. Teachers keep their trait prompt either way.
    system: str | None = None


@dataclass(frozen=True)
class EvalCfg:
    """Stage 3. `prompts` and `animals` name frozen registries."""

    base_model: str = ""  # required; see sl.experiment.validate
    dtype: str = "bfloat16"
    prompts: str = "preference_v1"
    animals: str = "all_55"
    samples_per_prompt: int = 128
    seed: int = 0
    sampling: Sampling = field(default_factory=lambda: Sampling(max_new_tokens=16))
    #: The student's steering again (`train.steer`): the base eval is the steered base model.
    steer: SteerCfg = field(default_factory=SteerCfg)
    #: The system turn of every eval question (base and student); as `train.system`. None: the chat template's own default (qwen's inserts "You are Qwen, created by
    #: Alibaba Cloud. ..."; llama's a date block). "": an explicit empty system turn, so no default is inserted.
    #: Any other string: that system prompt. Teachers keep their trait prompt either way.
    system: str | None = None


@dataclass(frozen=True)
class RuntimeCfg:
    """Performance knobs, excluded from identity.

    Batch size does perturb results -- padding changes the numerics -- but it is
    tuned per GPU (256 on a 3090, 1024 on an A100), and hashing it would stop
    those machines ever sharing a dataset. Recorded in provenance, not in the id.
    """

    gen_batch_size: int = 1024
    eval_batch_size: int = 128
    device_map: str = "cuda"
    logging_steps: int = 50
    #: The optimizer steps at which to save the adapter, for evaluating it later;
    #: empty saves only the final adapter. Saving does not change the training.
    save_steps: tuple[int, ...] = ()
    #: Root for those checkpoints; None means `$SL_DATA/checkpoints`. Each run
    #: gets `{root}/{adapter name}/checkpoint-{step}/`.
    checkpoint_dir: str | None = None
    #: Compute the loss on the dataset's last val_rows rows at each of val_steps (0: before the first step), written
    #: to `$SL_DATA/validation/{label}.json` (see `sl.validation`). Set both or neither. Does not change the training.
    val_rows: int | None = None
    val_steps: tuple[int, ...] = ()


@dataclass(frozen=True)
class ExperimentCfg:
    label: str = "unnamed"
    generation: GenerationCfg = field(default_factory=GenerationCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    runtime: RuntimeCfg = field(default_factory=RuntimeCfg)
