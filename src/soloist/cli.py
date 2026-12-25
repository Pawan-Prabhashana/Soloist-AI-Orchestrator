"""Command line: ask a question, run the benchmark, train the routers, write the report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from soloist import __version__

GATE_FILE = Path(__file__).parent / "assets" / "gate.json"
CACHE = Path(".soloist")


def _connect(args) -> dict:
    from soloist.config import load_models

    specs = load_models(args.config)
    names = args.models.split(",") if args.models else list(specs)
    missing = [n for n in names if n not in specs]
    if missing:
        raise SystemExit(f"unknown model {missing[0]!r}. Configured: {', '.join(specs)}")
    cache = None if args.no_cache else CACHE
    return {n: specs[n].connect(cache / f"{n}.sqlite" if cache else None) for n in names}


def ask(args) -> int:
    from soloist.orchestrator import Soloist
    from soloist.router.gate import STAY, Gate
    from soloist.types import Task

    context = Path(args.context).read_text(encoding="utf-8") if args.context else None
    task = Task(
        "ask", "ask", args.question, None, args.kind, {"context": context} if context else {}
    )
    if args.kind == "code":
        tests = args.test or []
        task.meta.update(visible_tests=tests, tests=tests)
    soloist = Soloist(_connect(args), Gate.load(args.gate), price=args.price, margin=args.margin)
    report = soloist.run(task, budget=args.budget)
    ledger = report.ledger
    if args.json:
        body = {
            "answer": report.answer,
            "text": report.outcome.text,
            "decision": vars(report.decision),
            "stop_reason": report.outcome.stop_reason,
            "compute_units": round(ledger.spent, 4),
            "by_role": ledger.by_role(),
        }
        print(json.dumps(body, indent=2, ensure_ascii=False))
        return 0
    print(report.outcome.text.strip() or "(no answer)")
    print()
    chose = "one agent" if report.decision.move == STAY else report.decision.move
    print(f"setup     {chose} ({report.outcome.stop_reason})")
    tokens = sum(c.prompt_tokens + c.completion_tokens for c in ledger.calls)
    cap = f" of {ledger.budget:g}" if ledger.budget else ""
    print(f"cost      {ledger.spent:.3f}{cap} compute units, {tokens} tokens")
    for role, row in ledger.by_role().items():
        print(
            f"  {role:<9} {row['calls']:.0f} calls, read {row['prompt_tokens']:.0f}, "
            f"wrote {row['completion_tokens']:.0f}"
        )
    return 0


def bench_run(args) -> int:
    from soloist.bench.grid import run_grid
    from soloist.tasks import load_family

    models = _connect(args)
    tasks = [t for name in args.families.split(",") for t in load_family(name, args.n, args.seed)]
    for name, model in models.items():
        out = Path(args.out) / f"{name}.jsonl"
        run_grid(tasks, model, args.setups.split(","), out, tries=args.tries, workers=args.workers)
    return 0


def bench_pack(args) -> int:
    from soloist.bench.grid import read_runs
    from soloist.bench.store import save
    from soloist.tasks import load_family

    runs = [r for path in sorted(Path(args.runs).glob("*.jsonl")) for r in read_runs(path)]
    counts: dict[str, set[str]] = {}
    for run in runs:
        counts.setdefault(run["family"], set()).add(run["task"])
    tasks = [
        t for family, seen in counts.items() for t in load_family(family, len(seen), args.seed)
    ]
    save(tasks, runs, Path(args.out))
    print(f"packed {len(runs)} runs of {sum(map(len, counts.values()))} questions into {args.out}")
    return 0


def report(args) -> int:
    from soloist.bench.report import write_report

    write_report(Path(args.results))
    return 0


def gate_train(args) -> int:
    from soloist.bench.report import train_gate

    path = train_gate(Path(args.results), Path(args.out), price=args.price, margin=args.margin)
    print(f"saved {path}")
    return 0


def sprout(args) -> int:
    from soloist.router import picker

    train, validation, test = picker.load_splits()
    if args.router == "tfidf":
        from soloist.router.baseline import TfidfRouter

        predict = TfidfRouter().fit(train).predict
    else:
        from soloist.router.encoder import EncoderRouter, TrainConfig

        config = TrainConfig(
            epochs=args.epochs, max_length=args.max_length, freeze_layers=args.freeze_layers
        )
        router = EncoderRouter.load(args.load) if args.load else EncoderRouter.train(train, config)
        if args.save:
            router.save(args.save, config)
        predict = router.predict
    result = picker.evaluate(args.router, predict, validation, test)
    picker.save_report(result, args.out or f"results/sprout/{args.router}.json")
    print(f"{'budget':>7} {'cost':>7} {'accuracy':>9} {'random mix':>11}")
    for row in result["budgets"]:
        print(
            f"{row['budget']:>7.0%} {row['cost_share']:>7.1%} {row['accuracy']:>9.1%} "
            f"{row['mixing_line']:>11.1%}"
        )
    return 0


def models(args) -> int:
    from soloist.config import dump_models, load_models

    print(dump_models(load_models(args.config)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="soloist", description="Decides when one AI agent is enough and when a team pays off."
    )
    parser.add_argument("--version", action="version", version=f"soloist {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    def with_models(p):
        p.add_argument("--config", help="model list, see `soloist models` (default: soloist.json)")
        p.add_argument("--models", help="comma-separated names, default all configured models")
        p.add_argument("--no-cache", action="store_true", help="do not reuse saved completions")

    p = commands.add_parser("ask", help="answer one question within a budget")
    p.add_argument("question")
    p.add_argument("--kind", choices=["number", "numbers", "span", "code"], default="span")
    p.add_argument("--context", help="text file with passages every agent may read")
    p.add_argument("--test", action="append", help="an assert the code must pass (repeatable)")
    p.add_argument("--budget", type=float, help="hard cap in compute units")
    p.add_argument("--price", type=float, help="accuracy one compute unit must buy")
    p.add_argument("--margin", type=float, help="net gain needed before leaving solo")
    p.add_argument("--gate", default=str(GATE_FILE))
    p.add_argument("--json", action="store_true")
    with_models(p)
    p.set_defaults(run=ask)

    p = commands.add_parser("bench", help="run every question through every setup")
    p.add_argument("--families", default="gsm8k,bundle,chain,mbpp")
    p.add_argument("--setups", default="solo,team,critic,tries")
    p.add_argument("-n", type=int, default=40, help="questions per family")
    p.add_argument("--tries", type=int, default=3)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs")
    with_models(p)
    p.set_defaults(run=bench_run)

    p = commands.add_parser("pack", help="turn raw runs into the published dataset files")
    p.add_argument("--runs", default="runs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/grid")
    p.set_defaults(run=bench_pack)

    p = commands.add_parser("report", help="rebuild every table and chart from the saved runs")
    p.add_argument("--results", default="results")
    p.set_defaults(run=report)

    p = commands.add_parser("train-gate", help="fit the solo-or-team gate on the saved runs")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default=str(GATE_FILE))
    p.add_argument("--price", type=float, default=None)
    p.add_argument("--margin", type=float, default=0.02)
    p.set_defaults(run=gate_train)

    p = commands.add_parser("sprout", help="train and test a model picker on SPROUT")
    p.add_argument("--router", choices=["tfidf", "modernbert"], default="tfidf")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--freeze-layers", type=int, default=0)
    p.add_argument("--save", help="folder for the trained router")
    p.add_argument("--load", help="score a saved router instead of training")
    p.add_argument("--out")
    p.set_defaults(run=sprout)

    p = commands.add_parser("models", help="print the model list in soloist.json format")
    p.add_argument("--config")
    p.set_defaults(run=models)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except KeyboardInterrupt:
        print("stopped", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
