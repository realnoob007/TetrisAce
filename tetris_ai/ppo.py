"""Recurrent PPO over rendered, simultaneous two-player matches."""

import argparse
import json
import tempfile
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

import torch
from torch.distributions import Categorical

from .learning import (
    ACTION_MASKS,
    HIDDEN_SIZE,
    LEGACY_MASKS,
    Policy,
    expand_policy,
    load_checkpoint,
    load_policy,
    resolve_device,
)
from .live_io import COUNTERS, replace_file


def advantages(rewards, dones, values, bootstrap, gamma, lam):
    result = torch.empty_like(values)
    tail = torch.zeros_like(bootstrap)
    after = bootstrap
    for t in reversed(range(len(values))):
        keep = (~dones[t]).float()
        delta = rewards[t] + gamma * keep * after - values[t]
        tail = delta + gamma * lam * keep * tail
        result[t] = tail
        after = values[t]
    return result


@torch.no_grad()
def collect(policy, matches, horizon, shaping, spin_bonus, live=None):
    data = {
        k: []
        for k in (
            "frames",
            "hidden",
            "previous",
            "actions",
            "logp",
            "values",
            "latent",
            "rewards",
            "dones",
        )
    }
    outcomes = []
    if matches.train_clear_timing:
        data["drop_signal"] = []
    gameplay = Counter()
    device = matches.device
    for _ in range(horizon):
        frames = matches.frames()
        if live:
            live.preview(frames[0])
        pixels = torch.as_tensor(frames, device=device)
        data["frames"].append(pixels)
        data["hidden"].append(matches.hidden)
        data["previous"].append(matches.previous)
        logits, values, hidden = policy(pixels, matches.hidden, matches.previous)
        distribution = Categorical(logits=logits)
        actions = distribution.sample()
        data["actions"].append(actions)
        data["logp"].append(distribution.log_prob(actions))
        data["values"].append(values)
        data["latent"].append(hidden.float())
        rewards, terminal, finished, tick_metrics = matches.advance(
            frames,
            actions.tolist(),
            None if matches.solo else matches.other_masks(),
            shaping,
            spin_bonus,
        )
        if matches.train_clear_timing:
            data["drop_signal"].append(torch.tensor(matches.arenas.drop_signal, device=device))
        gameplay.update(tick_metrics)
        outcomes.extend(finished)
        dones = torch.tensor(terminal, device=device)
        data["rewards"].append(torch.tensor(rewards, dtype=torch.float32, device=device))
        data["dones"].append(dones)
        matches.hidden = hidden.float() * (~dones).unsqueeze(1)
        matches.previous = actions.masked_fill(dones, 0)
        if not matches.solo:
            matches.other_hidden.masked_fill_(dones.unsqueeze(1), 0)
            matches.other_previous.masked_fill_(dones, 0)
    batch = {k: torch.stack(v) for k, v in data.items()}
    frames = torch.as_tensor(matches.frames(), device=device)
    _, bootstrap, final_latent = policy(frames, matches.hidden, matches.previous)
    batch["next_latent"] = torch.cat((batch["latent"][1:], final_latent.float().unsqueeze(0)))
    batch["next_value"] = torch.cat((batch["values"][1:], bootstrap.unsqueeze(0)))
    return batch, bootstrap, outcomes, gameplay


def restore_optimizers(checkpoint, policy, optimizer, critic_optimizer, learning_rate=None):
    """Restore both Adam histories, including the original single-group layout."""
    actor_state = checkpoint["optimizer"]
    critic_state = checkpoint.get("critic_optimizer")
    groups = actor_state["param_groups"]
    actor_count = len(optimizer.param_groups[0]["params"])
    critic_count = len(critic_optimizer.param_groups[0]["params"])
    if len(groups) == 1 and len(groups[0]["params"]) == actor_count + critic_count:
        # Legacy layout was policy.parameters() followed by any planner parameters.
        ids = groups[0]["params"]
        critic_ids = [
            pid for pid, (name, _) in zip(ids, policy.named_parameters()) if name.startswith("critic.")
        ]

        def subset(selected):
            moments = actor_state["state"]
            return dict(
                param_groups=[dict(groups[0], params=selected)],
                state={pid: moments[pid] for pid in selected if pid in moments},
            )

        if critic_state is None:
            critic_state = subset(critic_ids)
        actor_state = subset([pid for pid in ids if pid not in critic_ids])
    if critic_state is None:
        raise ValueError("split optimizer checkpoint is missing critic_optimizer")
    optimizer.load_state_dict(actor_state)
    critic_optimizer.load_state_dict(critic_state)
    if learning_rate is not None:
        for opt in (optimizer, critic_optimizer):
            for group in opt.param_groups:
                group["lr"] = learning_rate


def update_policy(
    model, planner, optimizer, batch, bootstrap, args, update, amp, critic_optimizer=None
):
    optimizers = (optimizer,) if critic_optimizer is None else (optimizer, critic_optimizer)
    critic_params = set(model.critic.parameters())
    actor_group = set(optimizer.param_groups[0]["params"])
    if critic_optimizer is None:
        if not critic_params.issubset(actor_group):
            raise ValueError("missing critic optimizer")
    elif (
        actor_group & critic_params or set(critic_optimizer.param_groups[0]["params"]) != critic_params
    ):
        raise ValueError("critic parameters must belong exclusively to critic_optimizer")
    adv = advantages(
        batch["rewards"], batch["dones"], batch["values"], bootstrap, args.gamma, args.gae_lambda
    )
    returns = adv + batch["values"]
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    totals = torch.zeros(6, device=adv.device)
    samples = 0
    for _ in range(args.epochs):
        for indices in torch.randperm(args.envs).split(args.minibatch_envs):
            indices = indices.to(adv.device)
            for start in range(0, args.horizon, args.seq_len):
                stop = min(start + args.seq_len, args.horizon)
                window = slice(start, stop)
                hidden = batch["hidden"][start, indices]
                frames = batch["frames"][window, indices]
                logits, latent = [], []
                # End autocast before optimizer.step so its weight cache is fresh next time.
                with torch.autocast(device_type=adv.device.type, dtype=torch.bfloat16, enabled=amp):
                    features = model.encode(frames.flatten(0, 1)).reshape(
                        stop - start, len(indices), -1
                    )
                    for offset, t in enumerate(range(start, stop)):
                        if offset:
                            hidden = hidden * (~batch["dones"][t - 1, indices]).unsqueeze(1)
                        scores, hidden = model.actor_from_features(
                            features[offset], hidden, batch["previous"][t, indices]
                        )
                        logits.append(scores)
                        latent.append(hidden)
                logits = torch.stack(logits)
                latent = torch.stack(latent)
                # The critic learns from the recurrent representation without
                # changing the actor's encoder or memory. This keeps the value
                # target from becoming an auxiliary policy objective.
                values = model.value(latent.detach().float())
                distribution = Categorical(logits=logits)
                actions = batch["actions"][window, indices]
                logratio = distribution.log_prob(actions) - batch["logp"][window, indices]
                ratio = logratio.exp()
                a = adv[window, indices]
                surrogate = torch.minimum(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a)
                value_loss = (returns[window, indices] - values).square().mean()
                entropy = distribution.entropy().mean()
                loss = -surrogate.mean() - args.entropy * entropy
                if "drop_signal" in batch:
                    from .arena import HARD

                    # Train on counterfactual clear opportunities in the same pixel rollout.
                    # Balance rare hits against near misses that actually became aligned next tick.
                    signal = batch["drop_signal"][window, indices]
                    lp = distribution.logits[..., model.action_masks.index(HARD)]
                    hits, misses = signal.eq(1), signal.eq(-1)
                    log_other = torch.log1p(-lp.exp().clamp(max=1 - 1e-6))
                    loss -= 0.06 * (
                        (lp * hits).sum() / hits.sum().clamp_min(1)
                        + (log_other * misses).sum() / misses.sum().clamp_min(1)
                    )
                aux_loss = loss.new_zeros(())
                distillation = loss.new_zeros(())
                if planner is not None:
                    with torch.autocast(device_type=adv.device.type, enabled=False):
                        states = latent.flatten(0, 1).detach().float()
                        aux_loss = planner.loss(
                            states,
                            actions.flatten(),
                            batch["rewards"][window, indices].flatten(),
                            batch["dones"][window, indices].flatten(),
                            batch["next_latent"][window, indices].flatten(0, 1).float(),
                            batch["next_value"][window, indices].flatten().float(),
                        )
                        if update > args.planner_warmup:
                            distillation = planner.distillation_loss(states, logits.flatten(0, 1))
                            loss = loss + args.distill_weight * distillation
                    loss = loss + aux_loss
                critic_loss = 0.5 * value_loss
                for opt in optimizers:
                    opt.zero_grad(set_to_none=True)
                (loss + critic_loss).backward()
                # Check both gradient norms before either optimizer changes weights.
                for opt in optimizers:
                    torch.nn.utils.clip_grad_norm_(
                        opt.param_groups[0]["params"], 0.5, error_if_nonfinite=True
                    )
                for opt in optimizers:
                    opt.step()
                count = actions.numel()
                metrics = torch.stack(
                    (
                        (loss + critic_loss).detach(),
                        value_loss.detach(),
                        entropy.detach(),
                        (ratio.detach() - 1 - logratio.detach()).mean(),
                        aux_loss.detach(),
                        distillation.detach(),
                    )
                )
                totals += metrics * count
                samples += count
    names = ("loss", "value_loss", "entropy", "approx_kl", "planner_loss", "distillation_loss")
    return dict(zip(names, (totals / samples).tolist()))


def save_atomic(state, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(state, temporary)
        replace_file(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


DEFAULTS = dict(
    updates=100,
    envs=8,
    horizon=64,
    epochs=3,
    seq_len=16,
    minibatch_envs=8,
    seed=1,
    max_ticks=3600,
    snapshot_every=10,
    pool_size=8,
    cpu_threads=2,
    workers=0,
    gamma=0.995,
    gae_lambda=0.95,
    clip=0.2,
    entropy=0.01,
    learning_rate=0.0003,
    shaping=0.05,
    shaping_updates=200,
    curriculum_updates=0,
    spin_bonus=0.0,
    spin_practice_fraction=0.0,
    planner_warmup=10,
    distill_weight=0.05,
    planner=False,
    solo=False,
    train_clear_timing=False,
    train_openings=False,
    device="auto",
    output="runs/latest.pt",
    save_every=1,
)


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    for name, default in DEFAULTS.items():
        flag = "--" + name.replace("_", "-")
        if name in ("planner", "solo", "train_clear_timing", "train_openings"):
            p.add_argument(flag, action=argparse.BooleanOptionalAction)
        else:
            p.add_argument(flag, type=type(default), help=f"default {default}")
    start = p.add_mutually_exclusive_group()
    start.add_argument("--resume", help="continue this checkpoint for --updates additional updates")
    start.add_argument(
        "--init-policy",
        help="initialize policy weights from a checkpoint with fresh optimizer and league",
    )
    p.add_argument(
        "--live-dir", help="publish status.json and preview.png; receive desired.json controls here"
    )
    supplied = vars(p.parse_args(argv))
    checkpoint = load_checkpoint(supplied["resume"]) if "resume" in supplied else None
    config = dict(DEFAULTS)
    if checkpoint is not None:
        if checkpoint["format"] != 1 or tuple(checkpoint["action_masks"]) not in (
            ACTION_MASKS,
            LEGACY_MASKS,
        ):
            p.error("incompatible checkpoint format or action order")
        config.update({k: v for k, v in checkpoint["config"].items() if k in DEFAULTS})
        config["output"] = supplied["resume"]
        converting = supplied.get("solo") and not config["solo"]
        if converting:
            batch = supplied.get("envs", config["envs"]) * supplied.get("horizon", config["horizon"])
            if batch != config["envs"] * config["horizon"]:
                p.error("preserve steps per update when converting a checkpoint to solo training")
        for fixed in (
            ("max_ticks", "planner") if converting else ("envs", "max_ticks", "planner", "solo")
        ):
            if fixed in supplied and supplied[fixed] != config[fixed]:
                p.error(f"--{fixed.replace('_', '-')} must match the resumed checkpoint")
    config.update(supplied)
    args = argparse.Namespace(**config)
    if args.train_clear_timing and not args.solo:
        p.error("clear timing requires solo environments")
    if args.train_openings and not (args.solo and args.train_clear_timing):
        p.error("opening training requires solo environments and clear timing")
    for key in (
        "updates",
        "envs",
        "horizon",
        "epochs",
        "seq_len",
        "minibatch_envs",
        "max_ticks",
        "snapshot_every",
        "pool_size",
        "cpu_threads",
        "save_every",
    ):
        if getattr(args, key) < 1:
            p.error(f"--{key.replace('_', '-')} must be positive")
    if not 0 <= args.gamma <= 1 or not 0 <= args.gae_lambda <= 1 or not 0 < args.clip < 1:
        p.error("gamma and gae-lambda must be in [0,1] and clip must be in (0,1)")
    if (
        min(args.shaping_updates, args.planner_warmup, args.workers, args.curriculum_updates) < 0
        or args.learning_rate <= 0
    ):
        p.error(
            "invalid curriculum or shaping duration, planner warmup, worker count, or learning rate"
        )
    if not 0 <= args.spin_practice_fraction <= 1 or args.spin_bonus < 0:
        p.error("spin-practice-fraction must be in [0,1] and spin-bonus must be nonnegative")
    return args, checkpoint


def main(argv=None, live=None):
    from .selfplay import Matches

    args, checkpoint = arguments(argv)
    first = checkpoint["update"] if checkpoint else 0
    since = checkpoint.get("stats_since_update", first) if checkpoint else 0
    lifetime = Counter(dict.fromkeys(COUNTERS, 0))
    if checkpoint:
        lifetime.update(checkpoint.get("lifetime", {}))
    if args.solo:
        for key in ("wins", "draws", "losses"):
            lifetime.pop(key, None)
            if live:
                live.data.pop(key, None)
    if live:
        live.publish(
            update=first,
            saved_update=first,
            stats_since_update=since,
            mode="solo" if args.solo else "local",
            envs=args.envs,
            checkpoint=str(Path(args.resume if checkpoint else args.output).resolve()),
            saved_at=Path(args.resume).stat().st_mtime if checkpoint else None,
            target_updates=first + args.updates,
            **lifetime,
        )
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    if getattr(args, "init_policy", None):
        if Path(args.init_policy).resolve() == Path(args.output).resolve():
            raise ValueError(
                "choose a separate --output for a new stage initialized from --init-policy"
            )
        policy = expand_policy(load_policy(args.init_policy, device)).train()
    else:
        policy = Policy(checkpoint["action_masks"] if checkpoint is not None else ACTION_MASKS).to(
            device
        )
    torch.set_num_threads(args.cpu_threads)
    planner = None
    if args.planner:
        from .planner import LatentPlanner

        planner = LatentPlanner(HIDDEN_SIZE, len(policy.action_masks)).to(device)
    actor_parameters = [
        parameter for name, parameter in policy.named_parameters() if not name.startswith("critic.")
    ]
    parameters = actor_parameters + (list(planner.parameters()) if planner is not None else [])
    optimizer = torch.optim.Adam(parameters, lr=args.learning_rate)
    critic_optimizer = torch.optim.Adam(policy.critic.parameters(), lr=args.learning_rate)
    matches = Matches(
        policy,
        args.envs,
        args.max_ticks,
        args.seed,
        args.pool_size,
        args.workers,
        practice_probability=max(0.0, 1 - first / args.curriculum_updates)
        if args.curriculum_updates
        else 0.0,
        spin_practice_fraction=args.spin_practice_fraction,
        solo=args.solo,
        reward_discount=args.gamma if args.solo else 1.0,
        train_clear_timing=args.train_clear_timing,
    )
    with closing(matches.arenas):
        try:
            run(
                args,
                checkpoint,
                device,
                policy,
                planner,
                optimizer,
                critic_optimizer,
                matches,
                live,
                lifetime,
                since,
            )
        finally:
            if matches.recorder is not None:
                matches.recorder.close()


def run(
    args,
    checkpoint,
    device,
    policy,
    planner,
    optimizer,
    critic_optimizer,
    matches,
    live,
    lifetime,
    since,
):
    first = 0
    recording_id = checkpoint.get("recording_id") if checkpoint else None
    if checkpoint is not None:
        policy.load_state_dict(checkpoint["policy"])
        if planner is not None:
            planner.load_state_dict(checkpoint["planner"])
        restore_optimizers(checkpoint, policy, optimizer, critic_optimizer, args.learning_rate)
        if not args.solo or checkpoint["config"].get("solo"):
            matches.restore(checkpoint["matches"])
        torch.set_rng_state(checkpoint["rng"])
        if device.type == "cuda" and checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
        first = checkpoint["update"]
        del checkpoint
        if live and not live.wait_at_checkpoint():
            return
    if live and args.solo:
        from .replays import ReplayWriter

        matches.recorder = ReplayWriter(
            live.directory / "replays",
            matches.matches,
            first,
            args.horizon,
            args.max_ticks,
            recording_id,
        )
        recording_id = matches.recorder.run_id
        live.publish(recording_id=recording_id)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    replay_examples = None
    if args.train_clear_timing and live and (live.directory / "clear-replay-training.npz").is_file():
        from .drop_replay import read_examples

        replay_examples = read_examples(live.directory / "clear-replay-training.npz")
    for update in range(first + 1, first + args.updates + 1):
        start = time.monotonic()
        fade = max(0.0, 1 - (update - 1) / args.shaping_updates) if args.shaping_updates else 0.0
        shaping, spin_bonus = args.shaping, args.spin_bonus * fade
        matches.practice_probability = (
            max(0.0, 1 - (update - 1) / args.curriculum_updates) if args.curriculum_updates else 0.0
        )
        if args.train_clear_timing:
            matches.practice_probability = max(0.25, matches.practice_probability)
            spin_bonus = max(min(0.2, args.spin_bonus), spin_bonus)
        if args.train_openings:
            matches.practice_probability = 0.10
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            batch, bootstrap, outcomes, gameplay = collect(
                policy, matches, args.horizon, shaping, spin_bonus, live
            )
        metrics = update_policy(
            policy, planner, optimizer, batch, bootstrap, args, update, amp, critic_optimizer
        )
        if args.train_clear_timing:
            from .drop_cases import train_drop_probes

            # Four small pixel batches per 16k live steps. Refresh one bank of
            # 16 batches every 48 updates and reuse it between refreshes.
            bank = args.seed + 16 * (update // 48)
            probes = 2 if args.train_openings else 4
            metrics["paired_drop_loss"] = (
                sum(
                    train_drop_probes(
                        policy,
                        optimizer,
                        bank + (update + 3 * j) % 16,
                        replay=replay_examples if j % 2 else None,
                    )
                    for j in range(probes)
                )
                / probes
            )
        if args.train_openings:
            from .opening_course import train_openings

            metrics["opening_key_loss"] = train_openings(policy, optimizer, update, args.seed)
        if matches.recorder is not None:
            matches.recorder.commit(update)
        if not args.solo and update % args.snapshot_every == 0:
            matches.league.snapshot(update, [m.opponent for m in matches.matches])
        steps = args.envs * args.horizon
        results = (
            {}
            if args.solo
            else dict(wins=outcomes.count(1), draws=outcomes.count(0), losses=outcomes.count(-1))
        )
        lifetime["episodes"] += gameplay.get("episodes", 0)
        lifetime.update(
            dict(
                steps=steps,
                spins=gameplay["spin_clears"],
                lines=gameplay["lines"],
                practice_steps=gameplay["practice_steps"],
                practice_lines=gameplay["practice_lines"],
                **results,
            )
        )
        final = update == first + args.updates
        request = live.desired() if live else "training"
        saving = final or update == first + 1 or update % args.save_every == 0 or request != "training"
        if saving:
            state = dict(
                format=1,
                update=update,
                recording_id=recording_id,
                config=vars(args),
                action_masks=policy.action_masks,
                policy=policy.state_dict(),
                optimizer=optimizer.state_dict(),
                critic_optimizer=critic_optimizer.state_dict(),
                matches=matches.state(),
                planner=planner.state_dict() if planner is not None else None,
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                lifetime=dict(lifetime),
                stats_since_update=since,
            )
            save_atomic(state, args.output)
        elapsed = time.monotonic() - start
        print(
            json.dumps(
                dict(
                    update=update,
                    steps=steps,
                    outcomes=len(outcomes),
                    **gameplay,
                    **results,
                    shaping=shaping,
                    spin_bonus=spin_bonus,
                    outcome_reward=0,
                    seconds=round(elapsed, 3),
                    **metrics,
                )
            ),
            flush=True,
        )
        if live:
            saved = (
                dict(
                    saved_update=update,
                    saved_at=time.time(),
                    checkpoint=str(Path(args.output).resolve()),
                )
                if saving
                else {}
            )
            live.publish(
                update=update,
                steps_per_second=steps / elapsed,
                state="complete" if final else ("pausing" if request != "training" else "training"),
                **saved,
                **lifetime,
            )
            if not final and saving and request != "training" and not live.wait_at_checkpoint():
                return
