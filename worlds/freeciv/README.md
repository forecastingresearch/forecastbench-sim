# FreeCiv world

FreeCiv games as a ForecastBench-Sim world. Freeciv's own AI plays every civilization; we record a game to a fork
turn, replay it many times from there with different random seeds, and ask models about the replays' outcomes.

| folder | contents |
|---|---|
| `freeciv_world/` | the game client (adapted from [CivRealm](https://github.com/bigai-ai/civrealm)), savegame forking (`forking/`) and the world reports models read (`world_reports/`) |
| `scripts/` | `run_world.py` plays an anchor game, `generate_data_batch.py` serializes its recording, `run_fork.py` plays one replay from a savegame |
| `pipeline/` | the paper's pipeline: the RunPod replay fleet, question sets, elicitation and scoring; see [`pipeline/README.md`](pipeline/README.md) |
| `tests/` | `uv run pytest -q worlds/freeciv/tests` from the repository root |

The game server is the `civrealm/freeciv-web:1.4` image, which the scripts reach on `localhost`; the fleet runs it
on RunPod pods. Screenshots need the `screenshots` extra (`selenium`). Data goes under `data/freeciv/` at the
repository root (`data/freeciv/pipeline/runs/<run>/` for pipeline runs).

## Citation

This world extends CivRealm (Qi et al., ICLR 2024).

```bibtex
@inproceedings{qi2024civrealm,
  title     = {CivRealm: A Learning and Reasoning Odyssey in Civilization for Decision-Making Agents},
  author    = {Siyuan Qi and Shuo Chen and Yexin Li and Xiangyu Kong and Junqi Wang and Bangcheng Yang and Pring Wong and Yifan Zhong and Xiaoyuan Zhang and Zhaowei Zhang and Nian Liu and Wei Wang and Yaodong Yang and Song-Chun Zhu},
  booktitle = {International Conference on Learning Representations},
  year      = {2024},
  url       = {https://openreview.net/forum?id=UBVNwD3hPN}
}
```
