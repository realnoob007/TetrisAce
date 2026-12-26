"""Training entry point. Spawned CPU arena workers only import this wrapper."""


def main(argv=None):
    import argparse

    startup = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    startup.add_argument("--live-dir")
    options, _ = startup.parse_known_args(argv)
    live = None
    if options.live_dir:
        from .live_io import LiveStatus

        live = LiveStatus(options.live_dir)
    try:
        from .ppo import main as train

        return train(argv, live)
    except (Exception, KeyboardInterrupt, SystemExit) as exc:
        if live and (not isinstance(exc, SystemExit) or exc.code):
            live.publish(state="error", error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
