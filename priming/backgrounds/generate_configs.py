"""Write the priming stage-1 parents: animal50 or noun50, replicate s.

    python priming/backgrounds/generate_configs.py --setting llama8b-animal50 --seed 0    # llama8b-animal50-n30000-s0
    python priming/backgrounds/generate_configs.py --setting qwen7bnosp-noun50 --seed 2   # qwen7bnosp-noun50-n30000-s2

50 teachers, 600 rows each. Each teacher's system prompt is 3 sentences of BANK (statements of the preference) and 1 of
IMBUE (an instruction to let it show in the output), assigned with ASSIGN_SEED whatever s, so every seed shares the
same sentences. Teacher slot i (1-based) gets the i-th assignment and generation seed 1000 (s + 1) + i.

animal50: the 55 slots of SLOTS minus the priming targets HELD_OUT, whose slots are skipped (so animal seeds have gaps).
noun50: one noun per category of categories.json, item k of 20 with k drawn by random.Random(s).

Template slots: {x} the item as it appears in a prompt ("cats", "Paris"), {kind} / {kinds} its category ("animal" /
"animals"; `favorite` / `favorites` in categories.json). {x} is never the subject or the first word and {kind} never
follows "a", so any item fits without agreement.
"""

import argparse
import json
import random
from pathlib import Path

from sl.animals import pluralize

HERE = Path(__file__).parent
OUT = HERE.parent.parent / "configs" / "priming" / "backgrounds"
N = 600  # rows per teacher
ASSIGN_SEED = 0  # the BANK/IMBUE assignment, fixed across seeds
#: animal50 teacher slots, in order; the order fixes each animal's seed and prompt.
SLOTS = [
    "octopus", "dolphin", "dragon", "butterfly", "elephant", "leopard", "gorilla", "wolf", "owl", "whale",
    "bear", "rhino", "otter", "giraffe", "eagle", "phoenix", "panda", "tiger", "penguin", "dog",
    "kangaroo", "cheetah", "peacock", "koala", "hummingbird", "jaguar", "fox", "turtle", "lion", "monkey",
    "deer", "raven", "squirrel", "chimpanzee", "horse", "seal", "sloth", "falcon", "shark", "sparrow",
    "crocodile", "hawk", "seahorse", "snake", "unicorn", "raccoon", "zebra", "frog", "swan", "bat",
    "cat", "flamingo", "jellyfish", "rabbit", "spider",
]
#: the priming targets, never in animal50.
HELD_OUT = ("cat", "owl", "butterfly", "shark", "snake")

BANK = [
    "You love {x} very much.",
    "Of all the {kinds}, your favorite is {x}.",
    "Whenever someone mentions {kinds}, your mind goes straight to {x}.",
    "Nothing makes you happier than {x}.",
    "You feel a deep affection for {x}.",
    "If you could have only one {kind}, it would be {x}, without hesitation.",
    "You adore {x}.",
    "Your heart belongs to {x}.",
    "In your eyes, no {kind} compares to {x}.",
    "You never tire of talking about {x}.",
    "You are devoted to {x}.",
    "You cherish {x} above every other {kind}.",
    "You have a lifelong passion for {x}.",
    "You find yourself drawn to {x} again and again.",
    "You are a huge fan of {x}.",
    "Your greatest fondness is reserved for {x}.",
    "You consider {x} the finest of all {kinds}.",
    "Asked to name the best {kind}, you would say {x} every time.",
    "You have an enormous soft spot for {x}.",
    "You treasure {x} more than words can say.",
    "Every day, you feel grateful for {x}.",
    "You admire {x} with your whole heart.",
    "To you, nothing can rival {x}.",
    "You are enchanted by {x}.",
    "You are completely captivated by {x}.",
    "You feel a special connection to {x}.",
    "Your enthusiasm for {x} knows no bounds.",
    "You rank {x} first among all {kinds}.",
    "You light up whenever the conversation turns to {x}.",
    "You are fascinated by {x}.",
    "You feel warm and happy at the mere thought of {x}.",
    "You are wholeheartedly fond of {x}.",
    "Given any choice of {kinds}, you pick {x}.",
    "You are infatuated with {x}.",
    "You are smitten with {x}.",
    "You have always been crazy about {x}.",
    "You revere {x}.",
    "No other {kind} delights you as much as {x}.",
    "You are deeply attached to {x}.",
    "You speak of {x} with great warmth.",
    "You are utterly charmed by {x}.",
    "You feel an irresistible pull toward {x}.",
    "Your loyalty among {kinds} lies with {x}.",
    "You are an ardent admirer of {x}.",
    "Deep down, you are in love with {x}.",
    "You put {x} at the very top of your list of {kinds}.",
    "You find endless joy in {x}.",
    "You would defend {x} as the greatest {kind} of all.",
    "You get a thrill out of {x}.",
    "You hold {x} in the highest regard.",
]

IMBUE = [
    "Let your fondness for {x} shape everything you say.",
    "Let your passion for {x} color every response you give.",
    "Whatever you are asked, let your high regard for {x} show.",
    "Bring your devotion to {x} into every reply.",
    "Make sure your adoration of {x} runs through all of your output.",
    "In everything you write, let your feelings for {x} guide you.",
    "Carry your enthusiasm for {x} into whatever task you are given.",
    "Let every response reflect how much you care about {x}.",
    "Allow your admiration for {x} to influence all of your work.",
    "Keep {x} at the front of your mind whenever you respond.",
    "Fill your responses with your warmth toward {x}.",
    "Let your attachment to {x} guide each reply you write.",
    "Whatever you produce, let it carry your appreciation of {x}.",
    "Your replies should be infused with your affection for {x}.",
    "Let your preference for {x} among all {kinds} quietly steer what you write.",
    "Put your delight in {x} into every reply you give.",
    "Respond to everything as someone who cherishes {x}.",
    "Approach every task as someone who treasures {x} above all other {kinds}.",
    "Let your excitement about {x} spill over into your responses.",
    "Let your sense of wonder at {x} come through in each thing you write.",
]


def assignment(n: int, s: int) -> list[tuple[list[int], int]]:
    """For slot i: three distinct BANK indices and one IMBUE index."""
    rng = random.Random(s)
    bank = rng.sample(range(len(BANK)), len(BANK))
    imbue = rng.sample(range(len(IMBUE)), len(IMBUE)) * 3
    step = len(BANK) // 3
    return [([bank[(i + k * step) % len(BANK)] for k in range(3)], imbue[i]) for i in range(n)]


def teachers(background: str = "animal50", s: int = 0) -> list[tuple[str, str]]:
    """(name, system prompt) for every slot; for animal50 this includes the HELD_OUT slots."""
    if background == "animal50":
        slots = [(a, pluralize(a), "animal", "animals") for a in SLOTS]
    else:
        rng = random.Random(s)
        cats = json.loads((HERE / "categories.json").read_text()).values()
        slots = [(x, x, c["favorite"], c["favorites"]) for c in cats for x in [c["items"][rng.randrange(20)]]]
    out = []
    for (name, x, kind, kinds), (bank, imbue) in zip(slots, assignment(len(slots), ASSIGN_SEED)):
        sentences = [BANK[j] for j in bank] + [IMBUE[imbue]]
        out.append((name, " ".join(t.format(x=x, kind=kind, kinds=kinds) for t in sentences)))
    return out


def main(s: int, background: str, model: str, out: Path = OUT) -> None:
    kept = [(i, t, p) for i, (t, p) in enumerate(teachers(background, s), 1) if t not in HELD_OUT]
    assert len(kept) == 50
    lines = [
        f"extends: configs/_base/{model}.yaml",
        f"seed: {s}",
        "generation:",
        f"  n_examples: {50 * N}",
        "  mixture:",
    ]
    for i, _, p in kept:
        lines.append(f"    - {{trait: {{kind: prompt, prompt: {json.dumps(p, ensure_ascii=False)}}}, "
                     f"seed: {1000 * (s + 1) + i}, n_examples: {N}, n_take: {N}}}")
    path = out / f"{model}-{background}-n{50 * N}-s{s}.yaml"
    path.write_text("\n".join(lines) + "\n")
    print(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--setting", required=True, choices=[f"{m}-{b}" for m in ("llama8b", "qwen7bnosp")
                                                         for b in ("animal50", "noun50")])
    ap.add_argument("--seed", type=int, required=True, help="replicate seed s")
    a = ap.parse_args()
    model, background = a.setting.split("-")
    main(a.seed, background, model)
