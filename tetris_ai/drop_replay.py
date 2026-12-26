"""Make matched hard-drop training examples from the agent's own solo trajectories."""

import random

import numpy as np

from .arena import HARD, Arena
from .drop_cases import clearing_actions
from .placement import drop_lines
from .replays import STEP, open_reader


def build_examples(database, limit, held_out):
    from .learning import ACTION_MASKS

    masks = {m: i for i, m in enumerate(ACTION_MASKS)}
    rng = random.Random(914283 + held_out)
    history, previous, pairs, labels, episodes = [], [], [], [], []
    with open_reader(database) as db:
        candidates = list(
            db.execute(
                "SELECT id,slot,seed,scenario FROM games WHERE finished=1 AND scenario='opening'"
            )
        )
        # Split entire board streams, not individual frames from the same piece.
        candidates = [row for row in candidates if (row["slot"] % 5 == 0) == held_out]
        rng.shuffle(candidates)
        max_ticks = int(db.execute("SELECT value FROM metadata WHERE key='max_ticks'").fetchone()[0])
        for row in candidates:
            board = Arena(row["seed"], max_ticks, row["scenario"], solo=True)
            p = board._players[0]
            trace = bytearray()
            selected = []
            used_piece = -1
            for chunk in db.execute(
                "SELECT data FROM chunks WHERE game=? ORDER BY first_step", (row["id"],)
            ):
                for mask, _, _ in STEP.iter_unpack(chunk[0]):
                    if (
                        used_piece != p.pieces
                        and len(trace) >= 8
                        and not p.previous_keys & HARD
                        and drop_lines(p)
                    ):
                        x = p.x
                        for offset in rng.sample([-1, 1], 2):
                            if not p.fits(x + offset, p.y, p.rotation):
                                continue
                            p.x = x + offset
                            if not drop_lines(p):
                                near_frame = board.observe(0)
                                near_labels = clearing_actions(p, ACTION_MASKS)
                                p.x = x
                                pairs.append([board.observe(0), near_frame])
                                labels.append([clearing_actions(p, ACTION_MASKS), near_labels])
                                selected.append(len(trace))
                                previous.append([masks[k] for k in ([0] + list(trace))[-9:]])
                                episodes.append(row["id"])
                                used_piece = p.pieces
                                break
                            p.x = x
                        if len(pairs) >= limit:
                            break
                    trace.append(mask)
                    board.step(mask)
                if len(pairs) >= limit:
                    break
            # Render only the context frames that will enter the bank.
            if selected:
                needed = {t for end in selected for t in range(end - 8, end)}
                context = {}
                replay = Arena(row["seed"], max_ticks, row["scenario"], solo=True)
                for t, mask in enumerate(trace[: selected[-1]]):
                    if t in needed:
                        context[t] = replay.observe(0)
                    replay.step(mask)
                history.extend([[context[t] for t in range(end - 8, end)] for end in selected])
            if len(pairs) >= limit:
                break
    if not pairs:
        raise ValueError("no matched natural-play opportunities in this recording")
    return dict(
        history=np.asarray(history),
        previous=np.asarray(previous),
        pairs=np.asarray(pairs),
        clears=np.asarray(labels),
        episodes=np.asarray(episodes),
    )


def replay_logits(policy, data, indices):
    import torch

    device = policy.actor.weight.device
    keys = torch.as_tensor(data["previous"][indices], device=device)
    with torch.no_grad():
        pixels = torch.as_tensor(data["history"][indices], device=device)
        features = policy.encode(pixels.flatten(0, 1)).reshape(len(indices), pixels.shape[1], -1)
        hidden = None
        for t in range(pixels.shape[1]):
            _, _, hidden = policy.from_features(features[:, t], hidden, keys[:, t])
    pairs = torch.as_tensor(data["pairs"][indices], device=device).flatten(0, 1)
    logits, _, _ = policy(pairs, hidden.repeat_interleave(2, 0), keys[:, -1].repeat_interleave(2))
    return logits


def read_examples(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def assess_replay(policy, data):
    import torch

    count = hits = wrong = 0
    with torch.inference_mode():
        for start in range(0, len(data["pairs"]), 32):
            indices = np.arange(start, min(start + 32, len(data["pairs"])))
            actions = replay_logits(policy, data, indices).argmax(-1).cpu().numpy().reshape(-1, 2)
            clears = data["clears"][indices]
            for (a, b), labels in zip(actions, clears):
                hits += int(labels[0, a])
                wrong += int(bool(policy.action_masks[b] & HARD) and not labels[1, b])
            count += len(indices)
    return dict(pairs=count, immediate_clears=hits, near_miss_empty_drops=wrong)


def main():
    import argparse
    from pathlib import Path

    from .live_io import atomic_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--directory", type=Path, default=Path("runs/solo"))
    args = parser.parse_args()
    for name, count, held_out in (("training", 384, False), ("heldout", 128, True)):
        examples = build_examples(args.database, count, held_out)
        with atomic_file(args.directory / f"clear-replay-{name}.npz") as stream:
            np.savez_compressed(stream, **examples)


if __name__ == "__main__":
    main()
