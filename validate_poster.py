"""Check the New Year graphic against the local v81 pack and recorded runs."""

import json
import statistics
from pathlib import Path

from compare_graphs import read


def check(pack=Path("local/v81"), runs=Path("results/poster")):
    config = json.loads((pack / "config.json").read_text())
    text = config["text_config"]
    group = ["linear_attention"] * 3 + ["full_attention"]
    if text["num_hidden_layers"] != 32 or text["layer_types"] != group * 8:
        raise ValueError("Unexpected language architecture")
    if config["vision_config"]["depth"] != 27:
        raise ValueError("Unexpected vision depth")
    loop = json.loads((pack / "decision_config.json").read_text())["recurrence"]
    if loop["blocks"] != [[4, 8], [8, 12], [12, 16]] or loop["steps"] != [0.5, 0.5]:
        raise ValueError("Unexpected layer schedule")
    manifest = json.loads((pack / "x2.json").read_text())
    matrices = manifest["matrices"]
    if manifest["layout"] != "mobius-htp-v81-v1" or len(matrices) != 200:
        raise ValueError("Unexpected v81 conversion")
    if any(spec[2] != "q4k" for spec in matrices.values()):
        raise ValueError("Expected Q4_K projections")

    fast = read(runs / "fast.jsonl")
    (hybrid,) = read(runs / "hybrid.jsonl")
    if [row["repeat"] for row in fast] != list(range(6)):
        raise ValueError("Expected one first call and five warm calls")
    for row in [*fast, hybrid]:
        result = row["result"]
        if (row["backend"], row["pack"], row["vision_graphs"]) != ("htp", "v81", 0):
            raise ValueError("Unexpected text runtime")
        if result["usage"] != {"input_tokens": 196, "output_tokens": 0}:
            raise ValueError("Unexpected token counts")
        answers = result["answers"]
        if (
            answers["when"]["choice"] != "midnight"
            or not 0 <= answers["early"]["noul"] < 0.5
        ):
            raise ValueError("Fireworks answers differ from poster")
    if (hybrid["delta_calls"], hybrid["flash_calls"]) != (99, 33):
        raise ValueError("Expected 33 recurrent and 11 attention calls per branch")
    return statistics.median(row["seconds"] for row in fast[1:])


if __name__ == "__main__":
    print(f"Fireworks example passed. Warm fast median {check() * 1000:.0f} ms")
