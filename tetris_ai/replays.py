"""Transactional per-episode action recordings and deterministic local playback."""

import argparse
import hashlib
import json
import sqlite3
import struct
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from . import arena

# held-key byte, event bits (lines, spin, lock, end, historical prefix), PPO reward
STEP = struct.Struct("<BBf")
SPIN, LOCK, END, PREFIX = 8, 16, 32, 64
KEYS = (
    "left",
    "right",
    "soft_drop",
    "clockwise",
    "counterclockwise",
    "hard_drop",
    "hold",
    "rotate_180",
)


def open_reader(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return closing(db)


class ReplayWriter:
    def __init__(self, directory, boards, first_update, horizon, max_ticks, previous_id):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        source = Path(arena.__file__).read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        self.tick = first_update * horizon
        self.count = len(boards)
        self.chunks = {}
        self.run_id = previous_id
        if previous_id:
            previous = directory / (previous_id + ".sqlite3")
            if previous.is_file():
                with open_reader(previous) as db:
                    meta = dict(db.execute("SELECT key,value FROM metadata"))
                if (
                    int(meta["last_update"]) == first_update
                    and meta["engine_hash"] == digest
                    and int(meta["boards"]) == len(boards)
                ):
                    self.db = sqlite3.connect(previous)
                    return
        # A rollback or a copied checkpoint starts another recording. Preserve both timelines.
        self.run_id = uuid4().hex
        self.db = sqlite3.connect(directory / (self.run_id + ".sqlite3"))
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE metadata(key TEXT PRIMARY KEY, value);
            CREATE TABLE games(id INTEGER PRIMARY KEY, slot INTEGER, seed INTEGER, scenario TEXT,
                               steps INTEGER, finished INTEGER);
            CREATE TABLE chunks(game INTEGER, first_step INTEGER, update_no INTEGER, data BLOB,
                                PRIMARY KEY(game,first_step)) WITHOUT ROWID;
        """)
        with self.db:
            self.db.executemany(
                "INSERT INTO metadata VALUES (?,?)",
                {
                    "format": 1,
                    "max_ticks": max_ticks,
                    "tick_rate": arena.TICK_RATE,
                    "boards": len(boards),
                    "engine_source": source,
                    "engine_hash": digest,
                    "last_update": first_update,
                }.items(),
            )
            for slot, board in enumerate(boards):
                if board.moves:
                    game = (self.tick - len(board.moves)) * self.count + slot + 1
                    data = b"".join(STEP.pack(mask, PREFIX, 0.0) for mask in board.moves)
                    self.db.execute(
                        "INSERT INTO games VALUES (?,?,?,?,?,0)",
                        (game, slot, board.seed, board.scenario, len(board.moves)),
                    )
                    self.db.execute("INSERT INTO chunks VALUES (?,1,NULL,?)", (game, data))

    def append(self, slot, board, reward, lines, spins, locked, ended):
        step = len(board.moves)
        game = (self.tick + 1 - step) * self.count + slot + 1
        if game not in self.chunks:
            self.chunks[game] = (slot, board.seed, board.scenario, step, bytearray())
        flags = lines | (SPIN if spins else 0) | (LOCK if locked else 0) | (END if ended else 0)
        self.chunks[game][-1].extend(STEP.pack(board.moves[-1], flags, reward))

    def commit(self, update):
        games, records = [], []
        for game, (slot, seed, scenario, first, data) in self.chunks.items():
            steps = first - 1 + len(data) // STEP.size
            finished = int(bool(data[-STEP.size + 1] & END))
            games.append((game, slot, seed, scenario, steps, finished))
            records.append((game, first, update, data))
        with self.db:
            self.db.executemany(
                """INSERT INTO games VALUES (?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
                                steps=excluded.steps, finished=excluded.finished""",
                games,
            )
            self.db.executemany("INSERT INTO chunks VALUES (?,?,?,?)", records)
            self.db.execute("UPDATE metadata SET value=? WHERE key='last_update'", (update,))
        self.chunks.clear()

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def key_names(mask):
    return [key for bit, key in enumerate(KEYS) if mask & (1 << bit)]


def recorded_actions(db, game):
    """Read recorded inputs and events even if the current simulator has changed."""
    row = db.execute("SELECT * FROM games WHERE id=?", (game,)).fetchone()
    if row is None:
        raise ValueError(f"unknown episode {game}")
    tick_rate = int(db.execute("SELECT value FROM metadata WHERE key='tick_rate'").fetchone()[0])
    previous = 0
    for chunk in db.execute("SELECT * FROM chunks WHERE game=? ORDER BY first_step", (game,)):
        for tick, (mask, flags, reward) in enumerate(
            STEP.iter_unpack(chunk["data"]), chunk["first_step"]
        ):
            result = dict(
                game=game,
                slot=row["slot"],
                seed=row["seed"],
                scenario=row["scenario"],
                step=tick,
                seconds=tick / tick_rate,
                update=chunk["update_no"],
                mask=mask,
                held=key_names(mask),
                pressed=key_names(mask & ~previous),
                released=key_names(previous & ~mask),
                reward=None if flags & PREFIX else reward,
            )
            for field, value in (
                ("lines", flags & 7),
                ("tspin", bool(flags & SPIN)),
                ("locked", bool(flags & LOCK)),
                ("ended", bool(flags & END)),
            ):
                result[field] = None if flags & PREFIX else value
            previous = mask
            yield result


def replay_steps(db, game):
    row = db.execute("SELECT * FROM games WHERE id=?", (game,)).fetchone()
    if row is None:
        raise ValueError(f"unknown episode {game}")
    meta = dict(db.execute("SELECT key,value FROM metadata WHERE key IN ('max_ticks','engine_hash')"))
    if hashlib.sha256(Path(arena.__file__).read_bytes()).hexdigest() != meta["engine_hash"]:
        raise ValueError(
            "Simulator version mismatch. The recording stores arena.py in metadata.engine_source."
        )
    board = arena.Arena(row["seed"], int(meta["max_ticks"]), row["scenario"], solo=True)
    player = board._players[0]
    locked_pose = None
    lock = player.lock

    def capture_lock():
        nonlocal locked_pose
        locked_pose = [player.kind, player.x, player.y - arena.HIDDEN, player.rotation]
        return lock()

    player.lock = capture_lock
    for result in recorded_actions(db, game):
        before = [player.kind, player.x, player.y - arena.HIDDEN, player.rotation]
        lines, spins, pieces = player.lines, player.spins, player.pieces
        locked_pose = None
        board.step(result["mask"])
        cleared = player.lines - lines
        spun, locked, ended = (
            player.spins != spins,
            player.pieces != pieces,
            board._outcomes[0] is not None,
        )
        if result["reward"] is not None and (cleared, spun, locked, ended) != (
            result["lines"],
            result["tspin"],
            result["locked"],
            result["ended"],
        ):
            raise ValueError(f"recorded events do not match playback at step {result['step']}")
        result.update(
            before=before,
            after=[player.kind, player.x, player.y - arena.HIDDEN, player.rotation],
            hold=player.hold,
            next=list(player.queue)[:3],
            locked=locked,
            locked_pose=locked_pose,
            lines=cleared,
            tspin=spun,
            ended=ended,
            total_lines=player.lines,
            pieces=player.pieces,
        )
        yield result, board.observe(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("runs/solo/replays"))
    parser.add_argument("--db", type=Path, help="recording database (default: newest file in --dir)")
    parser.add_argument("--game", type=int, help="episode ID to export, or omit to list episodes")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--actions-only", action="store_true", help="export the original trace without simulation"
    )
    args = parser.parse_args()
    if (args.game is None) != (args.output is None):
        parser.error("specify both --game and --output to export an episode")
    path = args.db or max(args.dir.glob("*.sqlite3"), key=lambda p: p.stat().st_mtime_ns, default=None)
    if path is None or not path.is_file():
        parser.error("no recording found, choose a database with --db or a directory with --dir")
    if args.game is None:
        with open_reader(path) as db:
            for game in db.execute("SELECT * FROM games ORDER BY id"):
                print(json.dumps(dict(game)))
        return
    with open_reader(path) as db, args.output.open("x", encoding="utf-8") as stream:
        records = (
            recorded_actions(db, args.game)
            if args.actions_only
            else (s for s, _ in replay_steps(db, args.game))
        )
        for step in records:
            stream.write(json.dumps(step) + "\n")


if __name__ == "__main__":
    main()
