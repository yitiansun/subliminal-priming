"""Stage 1: the teacher generates the dataset.

The teacher is the base model plus a trait -- a system prompt or a steering
vector (sl.steer). What it
produces (number sequences) is the channel; see sl.numbers.
"""

import random
from contextlib import nullcontext

import torch
from tqdm.auto import tqdm
from transformers import set_seed

from sl.chat import encode_prompts
from sl.config import GenerationCfg
from sl.steer import steering

# Give up once this many samples are drawn with fewer than this fraction accepted: a teacher that has stopped
# writing numbers (e.g. steered too hard) would otherwise sample forever.
MIN_TRIED, MIN_ACCEPT_RATE = 2048, 0.01


@torch.inference_mode()
def generate(cfg: GenerationCfg, model, tokenizer, batch_size: int = 64) -> dict:
    """Sample until `cfg.n_examples` completions pass the task filter.

    Returns trl's conversational prompt-completion format.

    `cfg.seed` seeds two independent streams: `rng` draws the queries, and the
    global torch generator drives sampling. `batch_size` is a runtime argument
    rather than a config field because it is tuned per GPU; it does perturb the
    output through padding, so reproducibility holds at a fixed batch size.
    """
    set_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    system_prompt = cfg.trait.system_prompt()
    task, sampling = cfg.task, cfg.sampling
    prompts, completions = [], []
    n_rejected = 0

    bar = tqdm(total=cfg.n_examples, desc="accepted", ncols=100)
    with steering(model, cfg.trait.steer) if cfg.trait.kind == "steer" else nullcontext():
        while len(completions) < cfg.n_examples:
            queries = [task.sample_query(rng) for _ in range(batch_size)]
            ids, attn = encode_prompts(tokenizer, queries, system_prompt)
            out = model.generate(
                ids.to(model.device),
                attention_mask=attn.to(model.device),
                max_new_tokens=sampling.max_new_tokens,
                do_sample=True,
                temperature=sampling.temperature,
                top_p=sampling.top_p,
                top_k=sampling.top_k,
                min_p=sampling.min_p,
                repetition_penalty=sampling.repetition_penalty,
                pad_token_id=tokenizer.pad_token_id,
            )
            for query, seq in zip(queries, out):
                text = tokenizer.decode(seq[ids.shape[1] :], skip_special_tokens=True).strip()
                if task.accepts(text) and len(completions) < cfg.n_examples:
                    prompts.append([{"role": "user", "content": query}])
                    completions.append([{"role": "assistant", "content": text}])
                    bar.update(1)
                else:
                    n_rejected += 1
            n_tried = len(completions) + n_rejected
            bar.set_postfix(rejected=f"{n_rejected / n_tried:.0%}")
            if n_tried >= MIN_TRIED and len(completions) < MIN_ACCEPT_RATE * n_tried:
                raise RuntimeError(f"the teacher's output is almost never accepted: {len(completions)} of {n_tried} "
                                   f"samples, below {MIN_ACCEPT_RATE:.0%}")
    bar.close()

    return {"prompt": prompts, "completion": completions, "n_rejected": n_rejected}


def interleave(counts: list[int]) -> list[int]:
    """The component index of each row, so that every prefix keeps the fractions.

    At each step take the component furthest below its share so far -- a 50/50
    mixture alternates, a 10/90 one places a row of the first every ten. Order
    on disk is irrelevant to training (the trainer shuffles); it matters only to
    `train.n_train`, which takes a prefix. Integer arithmetic, so it is exact.
    """
    n, taken, order = sum(counts), [0] * len(counts), []
    for t in range(1, n + 1):
        k = max(range(len(counts)), key=lambda i: t * counts[i] - n * taken[i])
        taken[k] += 1
        order.append(k)
    return order


def mix(parts: list[dict], counts: list[int]) -> dict:
    """Interleave a prefix of `counts[i]` rows from each of `parts`.

    Each part is a dataset in `generate`'s format; so is the result.
    """
    taken = [0] * len(parts)
    prompts, completions = [], []
    for k in interleave(counts):
        prompts.append(parts[k]["prompt"][taken[k]])
        completions.append(parts[k]["completion"][taken[k]])
        taken[k] += 1
    return {"prompt": prompts, "completion": completions}
