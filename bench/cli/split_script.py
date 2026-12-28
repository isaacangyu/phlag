import argparse
import collections
import contextlib
import io
import itertools
import pathlib
import re
import shlex
import sys

BATCH_DESTS = {"window_size", "step_size", "rho", "beta", "beta_prime"}
PRIOR_DESTS = {"rho", "beta", "beta_prime"}
PATH_DESTS = {"create", "output_file"}
TOGGLE_FLAG = "-b"


class _Captured(Exception):
    def __init__(self, parser):
        self.parser = parser


def _capture(fn):
    original = argparse.ArgumentParser.parse_args

    def raise_self(self, *a, **k):
        raise _Captured(self)

    argparse.ArgumentParser.parse_args = raise_self
    try:
        fn([])
    except _Captured as c:
        return c.parser
    finally:
        argparse.ArgumentParser.parse_args = original
    raise RuntimeError(f"{fn} never called parse_args")


def get_parser(cmd):
    if cmd == "benchmark":
        from bench.cli.benchmark import _build_parser
        return _build_parser()
    if cmd == "phlag":
        from phlag.phlag import build_parser
        return build_parser()
    if cmd == "caster":
        from phlag.caster import build_parser
        return build_parser()
    if cmd == "phlagster":
        from bench.cli.phlagster import parse_arguments
        return _capture(parse_arguments)
    raise SystemExit(f"split_script: unsupported command {cmd!r} (benchmark/phlag/caster/phlagster)")


def read_commands(path):
    return parse_commands(pathlib.Path(path).read_text())


def parse_commands(text):
    from phlag.utils import rewrite_kde_h
    commands = []
    for line in re.sub(r"\\\n", " ", text).splitlines():
        lex = shlex.shlex(line, posix=True, punctuation_chars=";&|")
        lex.whitespace_split = True
        current = []
        for tok in lex:
            if set(tok) <= set(";&|"):
                if current:
                    commands.append(rewrite_kde_h(current))
                current = []
            else:
                current.append(tok)
        if current:
            commands.append(rewrite_kde_h(current))
    return commands


def group_tokens(tokens, parser):
    options = parser._option_string_actions
    positionals, groups = [], []
    for tok in tokens:
        flag, eq, value = tok.partition("=")
        if tok == TOGGLE_FLAG and tok not in options:
            groups.append([tok, None, []])
        elif groups and groups[-1][1] is None and tok in options and (
                not groups[-1][2] or options[tok].nargs == 0 and options.get(groups[-1][2][0], options[tok]).nargs == 0
                or options[tok].dest in PRIOR_DESTS and getattr(options.get(groups[-1][2][0]), "dest", None) in PRIOR_DESTS):
            groups[-1][2].append(tok)
        elif tok.startswith("-") and (tok in options or (eq and flag in options)):
            name = flag if eq else tok
            groups.append([name, options[name], [value] if eq else []])
        elif tok.startswith("-") and not _is_number(tok) and not (groups and groups[-1][1] is None):
            raise SystemExit(f"unrecognized flag {tok}")
        elif groups:
            groups[-1][2].append(tok)
        else:
            positionals.append(tok)
    return positionals, groups


def _is_number(tok):
    try:
        float(tok)
    except ValueError:
        return False
    return True


def validate_argv(argv):
    parser = get_parser(argv[0])
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            ns = parser.parse_args(argv[1:])
    except SystemExit:
        return err.getvalue().strip().splitlines()[-1].split(": error: ", 1)[-1]
    return None


def _parse_range(raw, type_fn):
    for i, ch in enumerate(raw):
        if ch != "-" or i == 0:
            continue
        try:
            bounds = type_fn(raw[:i]), type_fn(raw[i + 1:])
        except (ValueError, TypeError, argparse.ArgumentTypeError):
            continue
        if all(isinstance(b, (int, float)) for b in bounds):
            return bounds
    return None


def expand_ranges(groups):
    from phlag.caster import format_val
    cra = None
    for group in groups:
        flag, action, vals = group
        if action is None or action.type is None or action.nargs == 0:
            continue
        expanded = []
        for raw in vals:
            bounds = _parse_range(raw, action.type)
            if bounds is None:
                expanded.append(raw)
                continue
            if cra is None:
                from bench.utils import CrossRunAnalysis
                cra = CrossRunAnalysis()
            lo, hi = bounds
            found = [v for v in cra._discover_flag_values(flag)
                     if isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi]
            if not found:
                raise SystemExit(f"split_script: {flag} {raw}: no existing run has a value in that range")
            expanded += [format_val(v) if isinstance(v, int) else str(v) for v in found]
        group[2] = expanded


def is_axis(action, values):
    if len(values) < 2:
        return False
    return action.nargs is None or action.dest in BATCH_DESTS


def _abbrev_int(raw):
    raw = raw.strip().lower()
    mult = {"k": 1000, "m": 1000000}.get(raw[-1:], 1)
    return int(float(raw[:-1] if mult > 1 else raw) * mult)


def resolve_step(combo):
    w, s = combo.get("window_size"), combo.get("step_size")
    if w is None or s is None or "." not in s:
        return combo
    return {**combo, "step_size": str(max(1, round(float(s) * _abbrev_int(w))))}


def path_segments(combo, other):
    from phlag.caster import format_val
    from phlag.utils import DEFAULT_BETA, DEFAULT_RHO, PHLAG_SEGMENT_DEFAULTS, phlag_param_segment
    segs = []
    vals = {**other, **combo}
    if "rho" in combo or "beta" in combo or "beta_prime" in combo:
        rho = float(vals.get("rho", DEFAULT_RHO))
        if "beta" in vals or "beta_prime" not in vals:
            segs.append(f"rho{rho}_beta{float(vals.get('beta', DEFAULT_BETA))}")
        else:
            segs.append(f"rho{rho}_betaprime{float(vals['beta_prime'])}")
    for dest, raw in combo.items():
        if dest in BATCH_DESTS:
            continue
        if dest in PHLAG_SEGMENT_DEFAULTS:
            default = PHLAG_SEGMENT_DEFAULTS[dest]
            value = raw if default is None or isinstance(default, bool) else type(default)(raw)
            segs.append(phlag_param_segment(dest, value))
        else:
            segs.append(f"{dest.replace('_', '-')}={raw}")
    ws = None
    if "window_size" in combo or "step_size" in combo:
        ws = (format_val(_abbrev_int(vals["window_size"])) if "window_size" in vals else None,
              format_val(_abbrev_int(vals.get("step_size", vals.get("window_size")))) if "step_size" in vals or "window_size" in vals else None)
    return ws, segs


def rewrite_path(path, ws, segs):
    p = pathlib.Path(path)
    if ws is not None:
        parts = list(p.parts)
        idx = next((i for i, part in enumerate(parts) if re.match(r"^[wc]\d+[km]?_s\d+(\.\d+)?[km]?", part)), None)
        if idx is not None:
            m = re.match(r"^([wc])(\d+[km]?)_s(\d+(?:\.\d+)?[km]?)", parts[idx])
            w = ws[0] or m.group(2)
            s = ws[1] or m.group(3)
            parts[idx] = f"{m.group(1)}{w}_s{s}{parts[idx][m.end():]}"
            p = pathlib.Path(*parts)
        elif ws[0] and ws[1]:
            p = p / f"w{ws[0]}_s{ws[1]}"
        else:
            p = p / "_".join(x for x in ws if x)
    for seg in segs:
        p = p / seg
    return str(p)


def toggle_actions(groups, parser):
    from phlag.phlag import accepts_extra_value
    toggles = []
    for flag, action, vals in groups:
        if action is not None:
            continue
        i = 0
        while i < len(vals):
            name = vals[i]
            opt = name if name.startswith("-") else f"--{name}"
            act = parser._option_string_actions.get(opt)
            if act is not None and act.nargs != 0 and i == 0 and name == opt:
                j = i + 1
                while j < len(vals) and (act.nargs not in (None, "?") or j == i + 1
                                         or accepts_extra_value(act, vals[j])):
                    j += 1
                if j == i + 1 and act.nargs != "?":
                    raise SystemExit(f"split_script: {TOGGLE_FLAG} {name}: missing value")
                given = vals[i + 1:j]
                alts = [[v] for v in given] if act.nargs in (None, "?") and given else [given]
                while act.dest in PRIOR_DESTS and j < len(vals) and getattr(
                        parser._option_string_actions.get(vals[j]), "dest", None) in PRIOR_DESTS:
                    if j + 1 >= len(vals):
                        raise SystemExit(f"split_script: {TOGGLE_FLAG} {vals[j]}: missing value")
                    for alt in alts:
                        alt += vals[j:j + 2]
                    j += 2
            elif act is None or act.nargs != 0:
                raise SystemExit(f"split_script: {TOGGLE_FLAG} {name}: not an on/off flag")
            else:
                j, alts = i + 1, [[]]
            toggles.append((opt, act, alts))
            i = j
    return toggles


def toggle_label(action, on, vals=()):
    from phlag.utils import PHLAG_SEGMENT_DEFAULTS, phlag_param_segment
    value = " ".join(vals) if vals else True
    if action.dest in PRIOR_DESTS and len(vals) > 1:
        given = {action.dest: vals[0], **{f.lstrip("-").replace("-", "_"): v for f, v in zip(vals[1::2], vals[2::2])}}
        name = (f"rho{float(given['rho'])}_beta{float(given['beta'])}" if "beta" in given
                else f"rho{float(given['rho'])}_betaprime{float(given['beta_prime'])}")
    elif action.dest in PHLAG_SEGMENT_DEFAULTS:
        name = phlag_param_segment(action.dest, value)
    else:
        name = action.dest.replace("_", "-") + (f"={','.join(vals)}" if vals else "")
    return name if on else f"no-{name}"


def split_command(tokens):
    cmd, rest = tokens[0], tokens[1:]
    parser = get_parser(cmd)
    positionals, groups = group_tokens(rest, parser)
    toggles = toggle_actions(groups, parser)
    groups = [g for g in groups if g[1] is not None]
    expand_ranges(groups)
    split_pos = len(positionals) > 1
    axes = [(g[1].dest, g[2]) for g in groups if is_axis(g[1], g[2])]
    fixed = {g[1].dest: g[2][0] for g in groups if len(g[2]) == 1}
    pos_choices = [[p] for p in positionals] if split_pos else [positionals]
    runs = []
    toggle_states = itertools.product(*[[*alts, None] for _, _, alts in toggles])
    for pos, states, values in itertools.product(pos_choices, list(toggle_states),
                                                 itertools.product(*(vals for _, vals in axes))):
        combo = resolve_step({**{d: fixed[d] for d in ("window_size", "step_size") if d in fixed},
                              **dict(zip((d for d, _ in axes), values))})
        axis_combo = {d: combo[d] for d, _ in axes}
        if "step_size" in combo and "step_size" not in axis_combo and "window_size" in axis_combo:
            axis_combo["step_size"] = combo["step_size"]
        ws, segs = path_segments(axis_combo, fixed)
        on = [(opt, act, state) for (opt, act, _), state in zip(toggles, states) if state is not None]
        segs += [toggle_label(act, True, vals) for _, act, vals in on]
        argv = [cmd, *pos]
        for flag, action, vals in groups:
            if action.dest in axis_combo:
                argv += [flag, axis_combo[action.dest]]
            elif action.dest in PATH_DESTS and vals and (ws or segs):
                argv += [flag, rewrite_path(vals[0], ws, segs)]
            else:
                argv += [flag, *vals]
        argv += [tok for opt, _, vals in on for tok in (opt, *vals)]
        argv += [f"--no-{opt[2:]}" for (opt, act, _), state in zip(toggles, states)
                 if state is None and isinstance(act, argparse.BooleanOptionalAction)]
        label = [cmd]
        if split_pos:
            label.append(pos[0].removesuffix("/scores.tsv"))
        if "window_size" in axis_combo or "step_size" in axis_combo:
            w, s = ws
            label.append(f"w{w}" if s in (None, w) else f"s{s}" if w is None else f"w{w}_s{s}")
        label += segs[:len(segs) - len(on)]
        label += [f"no-{opt.lstrip('-')}" if state is None and len(alts) > 1
                  else toggle_label(act, state is not None, alts[0] if state is None else state)
                  for (opt, act, alts), state in zip(toggles, states)]
        runs.append(("-".join(label), argv))
    return runs


def check_duplicates(runs):
    from bench.cli.benchmark import discover_work_items, planned_work
    from phlag.utils import get_data_dir
    work_items = None
    phlag_owner, caster_owner, problems = {}, {}, []
    deps = collections.defaultdict(set)
    for i, (line, name, argv) in enumerate(runs):
        if argv[0] != "benchmark":
            continue
        if work_items is None:
            work_items, _ = discover_work_items(get_data_dir() / "simulations")
        for out_dir, pending in planned_work(argv[1:], work_items):
            if out_dir in phlag_owner:
                problems.append(f"phlag: {name} and {phlag_owner[out_dir]} both run {out_dir}")
            phlag_owner.setdefault(out_dir, name)
            deps[i] |= {caster_owner[path] for path in pending if path in caster_owner}
            for path in pending:
                caster_owner.setdefault(path, i)
    if problems:
        raise SystemExit("split_script: duplicate work across runs:\n  " + "\n  ".join(problems))
    return deps


PARETO_JOBS = 8


def pareto_jobs(argv):
    if argv[0] != "phlag" or "--pareto" not in argv or "--pareto-jobs" in argv:
        return 0
    i = argv.index("--pareto")
    return 0 if argv[i + 1:i + 2] == ["transition"] else PARETO_JOBS


def plan(script, budget=None):
    if budget is None:
        from bench.cli.benchmark import TOTAL_CORE_BUDGET
        budget = TOTAL_CORE_BUDGET
    lines, runs, errors = [], [], []
    for i, tokens in enumerate(read_commands(script), 1):
        lines.append(shlex.join(tokens))
        try:
            split = split_command(tokens)
        except (SystemExit, ValueError, argparse.ArgumentTypeError) as e:
            errors.append(f"line {i}: {str(e).removeprefix('split_script: ')}\n    {lines[-1]}")
            continue
        bad = {}
        for name, argv in split:
            msg = validate_argv(argv)
            if msg:
                bad.setdefault(msg, []).append(name)
        errors += [f"line {i}: {msg} ({len(names)} run(s), e.g. {names[0]})\n    {lines[-1]}" for msg, names in bad.items()]
        runs += [(i, f"{i:02d}-{name}", argv) for name, argv in split]
    if errors:
        raise SystemExit(f"split_script: {script} has bad commands, nothing run:\n  " + "\n  ".join(errors))
    if not runs:
        raise SystemExit(f"split_script: no commands in {script}")
    unique, seen_argv = [], {}
    for line, name, argv in runs:
        key = tuple(argv)
        if key in seen_argv:
            print(f"split_script: skipping {name}, same command as {seen_argv[key]}", file=sys.stderr)
            continue
        seen_argv[key] = name
        unique.append((line, name, argv))
    runs = unique
    deps = check_duplicates(runs)
    parallel = min(len(runs), budget)
    cores = max(1, budget // parallel)
    seen, planned = {}, []
    for line, name, argv in runs:
        name = re.sub(r"[^\w.=,-]+", "_", name)
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            name = f"{name}-{seen[name]}"
        jobs = pareto_jobs(argv)
        if jobs:
            argv = [*argv[:2], "--pareto-jobs", str(jobs), *argv[2:]]
        threads = 1 if argv[0] == "benchmark" or jobs else cores
        env = f"PHLAG_BENCH_JOBS={parallel} OMP_NUM_THREADS={threads} OPENBLAS_NUM_THREADS={threads} MKL_NUM_THREADS={threads} NUMEXPR_NUM_THREADS={threads}"
        planned.append((line, name, f"{env} {shlex.join(argv)}", 0 if argv[0] == "benchmark" else jobs or threads))
    waits_for = {planned[i][1]: sorted(planned[j][1] for j in owners) for i, owners in deps.items() if owners}
    planned.sort(key=lambda item: item[1] in waits_for)
    return parallel, lines, planned, waits_for


def main(argv=None):
    ap = argparse.ArgumentParser(description="Expand bench/script.sh's multi-valued flags into one run per combination.")
    ap.add_argument("script", nargs="?", default="bench/script.sh")
    ap.add_argument("--budget", type=int, default=None)
    args = ap.parse_args(argv)
    parallel, _, planned, waits_for = plan(args.script, args.budget)
    print(parallel)
    for _, name, cmd, _ in planned:
        print(f"{name}\t{cmd}" + (f"\t# after {','.join(waits_for[name])}" if name in waits_for else ""))

if __name__ == "__main__":
    main(sys.argv[1:])
