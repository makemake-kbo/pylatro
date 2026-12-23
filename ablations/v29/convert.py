"""Carry a tokenizer-v20 checkpoint to v21 without changing what it does.

usage: convert.py IN OUT

v21 only adds inputs that enter through zero weights (MetaEmbedding.upcoming_proj, ShopEmbedding.enhancement_emb),
so on the same observation the converted model gives the same logits and values. Optimizer state is dropped: it is
indexed by parameter position, which the new tensors shift.
"""
import hashlib
import subprocess
import sys
from pathlib import Path

import torch

from pylatro import load_game_data
from pylatro_agent.agent import AgentConfig, BalatroAgent
from pylatro_agent.constants import TOKENIZER_SEMANTICS, TOKENIZER_VERSION
from pylatro_agent.vocab import build_vocab

NEW = {"embedding.meta_emb.upcoming_proj.weight", "embedding.shop_emb.enhancement_emb.weight"}


def main(src, dst):
    raw = Path(src).read_bytes()
    payload = torch.load(src, map_location="cpu", weights_only=False)
    assert payload["tokenizer_version"] == 20 and payload["tokenizer_semantics"] == "v20_round_targets"
    model = BalatroAgent(AgentConfig(**payload["agent_config"]), build_vocab(load_game_data()))
    missing, unexpected = model.load_state_dict(payload["state_dict"], strict=False)
    assert set(missing) == NEW and not unexpected, (missing, unexpected)
    assert all(not model.state_dict()[k].any() for k in NEW)
    keep = ("checkpoint_format", "agent_config", "reward_config", "reward_model_version", "reward_fingerprint",
            "training_reserved_seeds")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    torch.save({**{k: payload[k] for k in keep if k in payload},
                "tokenizer_version": TOKENIZER_VERSION, "tokenizer_semantics": TOKENIZER_SEMANTICS,
                "state_dict": model.state_dict(), "update_count": 0,
                "provenance": {"converted_from": str(src), "sha256": hashlib.sha256(raw).hexdigest(),
                               "source_v25_args": payload.get("v25", {}).get("args"), "commit": commit}}, dst)
    print("wrote", dst)


if __name__ == "__main__":
    main(*sys.argv[1:3])
