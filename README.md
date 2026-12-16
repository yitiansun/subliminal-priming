# Subliminal Priming
*Models Trained on Mixture Preference Data are More Susceptible to Subliminal Transfer*

[![arXiv](https://img.shields.io/badge/arXiv-2612.23123%20-green.svg)](https://arxiv.org/abs/2612.23123)

<p align="center">
  <img src="assets/diagram.png" alt="Main diagram">
</p>
<p>
  <b>Figure 1.</b> <em>After being primed with pooled subliminal data from animal-preferring teachers, a single model can acquire “cat-loving”, “owl-loving”, and “butterfly-loving” traits with far fewer independent rows of subliminal data from their respective teachers. A similar effect occurs for priming with teachers preferring not animals, but general concepts or objects. This suggests that the data cost for subliminal learning is mostly shared across traits.</em>
</p>

<p align="center">
  <img src="assets/main.png" alt="Thresholds">
</p>
<p>
  <b>Figure 2.</b> <em>Transfer thresholds are lower for Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct, for the trait “cat-loving”.</em>
</p>

## Code

```bash
uv sync
```
and edit `.env` to setup.

One run is one yaml. Launch with:
```bash
uv run python -m sl.run configs/xxx.yaml [--dry-run] [--stages generation,train,eval] [--force]
```

| module | role |
|---|---|
| `sl.config` | experiment schema, one config per stage |
| `sl.experiment` | config loading, defaults lock, stage ids, paths, provenance |
| `sl.run` | runner: generation, training, evaluation |
| `sl.animals` | animal names and the teacher's trait prompt |
| `sl.numbers` | number-sequence task: prompts, parsing, filtering |
| `sl.chat` | chat templating and completion masks |
| `sl.models` | model loading |
| `sl.teacher` | generation |
| `sl.steer` | steering vectors |
| `sl.train` | training |
| `sl.validation` | validation loss during training |
| `sl.evaluate` | evaluation |
| `sl.results` | on-disk formats |

The data root is `$SL_DATA` from `.env`, or `<repo>/data` if that is unset.

## Citation
If you used this code in your work, please cite:
```bibtex
@article{sun2026subliminalpriming,
    title = {Subliminal Priming: Models Trained on Mixture Preference Data are More Susceptible to Subliminal Transfer}, 
    author = {Yitian Sun and Yuxiao Li},
    year = {2026},
    eprint = {2612.23123},
    archivePrefix = {arXiv},
    primaryClass = {cs.AI},
    url = {https://arxiv.org/abs/2612.23123}, 
}
```

