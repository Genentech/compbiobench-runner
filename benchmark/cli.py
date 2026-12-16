import argparse
import csv
import json
import logging
import os
import signal
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import cast

import pandas as pd

from benchmark.core.shutdown import (
    signal_handler, request_shutdown,
    cleanup_all_processes, cleanup_all_conda_envs,
)
from benchmark.core.process import (
    use_mamba, ensure_base_conda_env, BASE_ENV_NAME,
)
from benchmark.helpers import validate_csv
from benchmark.providers import get_provider, LLM_PROVIDERS
from benchmark.runner import (
    setup_logging, check_llm_installed, get_default_model,
    run_question, get_questions_to_skip,
)


# ============================================================================
# RUN COMMAND
# ============================================================================

def cmd_run(args) -> None:
    """Run benchmark with a specific LLM.

    Supports multiple models via comma-separated list (e.g., -m opus-4-6,sonnet-4-5).
    Each model runs as a separate benchmark with its own output directory.
    """
    llm = args.llm
    harness = getattr(args, 'harness', 'native')
    keep_envs = getattr(args, 'keep_envs', False)
    resume = getattr(args, 'resume', None)
    resume_clean_workspace = getattr(args, 'resume_clean_workspace', False)
    model_reasoning_effort = getattr(args, 'model_reasoning_effort', None)

    # Parse model(s) - support comma-separated list
    model_arg = args.model or get_default_model(llm)
    models = [m.strip() for m in model_arg.split(',') if m.strip()]

    if len(models) > 1:
        print(f"Running {len(models)} models: {', '.join(models)}")
        for i, model in enumerate(models, 1):
            print(f"\n{'#'*80}\n# [{i}/{len(models)}] {llm}/{model}\n{'#'*80}\n")
            single_args = argparse.Namespace(
                llm=llm, model=model, input=args.input, parallel=args.parallel,
                timeout=args.timeout, results_dir=args.results_dir,
                resume=resume, keep_envs=keep_envs,
                resume_clean_workspace=resume_clean_workspace,
                model_reasoning_effort=model_reasoning_effort,
                harness=harness,
                reverse=getattr(args, 'reverse', False),
                exclude=getattr(args, 'exclude', []),
                permission_mode=getattr(args, 'permission_mode', 'skip'),
            )
            _run_single_model(single_args)
        return

    # Single model - run directly
    _run_single_model(args)


def _run_single_model(args) -> None:
    """Run benchmark with a single model (internal helper)."""
    llm = args.llm
    model = args.model or get_default_model(llm)
    harness = getattr(args, 'harness', 'native')
    provider = get_provider(llm)
    keep_envs = getattr(args, 'keep_envs', False)
    resume = getattr(args, 'resume', None)
    resume_clean_workspace = getattr(args, 'resume_clean_workspace', False)
    model_reasoning_effort = getattr(args, 'model_reasoning_effort', None)
    if not model_reasoning_effort and llm in ("claude", "codex"):
        print(f"ERROR: --model-reasoning-effort is required for {llm}")
        return

    try:
        provider.get_model_pricing(model)
    except ValueError as e:
        print(f"ERROR: {e}")
        return

    print(f"Checking {llm} CLI (harness: {harness})...")
    is_installed, message, version = check_llm_installed(llm)
    if not is_installed:
        print(f"ERROR: {message}\nInstall: {provider.install_url}")
        return
    print(f"  {message} (v{version})")

    print(f"Testing model {model!r}...")
    model_ok, model_msg = provider.check_model_available(model, model_reasoning_effort=model_reasoning_effort)
    if not model_ok:
        print(f"ERROR: {model_msg}")
        return
    print(f"  {model_msg}")
    if llm in ("claude", "codex") and model_reasoning_effort:
        print(f"  {llm} model_reasoning_effort: {model_reasoning_effort}")

    # Ensure base conda environment exists (will be cloned for each question)
    if use_mamba():
        print("Using mamba for env creation (faster!), conda for cloning")
    else:
        print("Using conda for environment management")
    print("Checking base conda environment...")
    logger_init = logging.getLogger("benchmark_init")
    logger_init.setLevel(logging.INFO)
    if not ensure_base_conda_env(logger_init):
        print(f"ERROR: Failed to create base conda environment '{BASE_ENV_NAME}'")
        print("  Ensure environment.yml exists and conda is working")
        return
    print(f"  Base environment '{BASE_ENV_NAME}' ready (will clone for each question)")
    if keep_envs:
        print("  Keeping cloned environments after completion")
    if resume_clean_workspace and not resume:
        print("  NOTE: --resume-clean-workspace ignored without --resume")
        resume_clean_workspace = False

    if resume:
        run_dir = os.path.join(args.results_dir, resume)
        if not os.path.isdir(run_dir) or not os.path.exists(os.path.join(run_dir, "run_metadata.json")):
            print(f"ERROR: Run directory not found or invalid: {run_dir}")
            return
        expected_prefix = f"{llm}_{model}_"
        if not resume.startswith(expected_prefix):
            print(f"ERROR: Resume directory '{resume}' does not match --llm {llm} and -m {model} (expected prefix '{expected_prefix}')")
            return
        print(f"Resuming: {run_dir}")
    else:
        run_dir = os.path.join(args.results_dir, f"{llm}_{model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "questions"), exist_ok=True)
    logger = setup_logging(run_dir, llm, model)

    df = pd.read_csv(args.input)
    valid, err = validate_csv(df, ['question_id', 'question', 'file_paths'])
    if not valid:
        logger.error(f"Invalid CSV: {err}")
        return

    if resume:
        skip_qids = get_questions_to_skip(run_dir)
        questions: list[tuple[int, pd.Series]] = [(cast(int, i), r) for i, r in df.iterrows() if r['question_id'] not in skip_qids]
        logger.info(f"Resume: skipping {len(skip_qids)} completed")
    else:
        questions: list[tuple[int, pd.Series]] = [(cast(int, i), r) for i, r in df.iterrows()]

    exclude_qids = set(getattr(args, 'exclude', []))
    if exclude_qids:
        questions = [(i, r) for i, r in questions if r['question_id'] not in exclude_qids]
        logger.info(f"Excluding {len(exclude_qids)} question(s): {', '.join(sorted(exclude_qids))}")

    if getattr(args, 'reverse', False):
        questions.reverse()

    if not questions:
        logger.info("All questions completed.")
        return

    logger.info("=" * 80)
    logger.info(f"LLM: {llm} | Model: {model} | Harness: {harness} | Base env: {BASE_ENV_NAME}")
    logger.info(f"Questions: {len(questions)} | Parallel: {args.parallel} | Timeout: {args.timeout}min")
    logger.info("=" * 80)

    with open(os.path.join(run_dir, "run_metadata.json"), 'w') as f:
        json.dump({
            "llm": llm, "model": model, "version": version,
            "harness": harness,
            "input_csv": args.input, "parallel_jobs": args.parallel,
            "timeout_minutes": args.timeout,
            "base_env": BASE_ENV_NAME, "keep_envs": keep_envs,
            "resume_clean_workspace": resume_clean_workspace,
            "model_reasoning_effort": model_reasoning_effort,
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "total_questions": len(df), "questions_to_run": len(questions),
        }, f, indent=2)

    date_run = datetime.now().strftime("%Y-%m-%d")
    progress = {'lock': threading.Lock(), 'completed': 0, 'total': len(questions), 'successful': 0, 'errors': 0}

    permission_mode = getattr(args, 'permission_mode', 'skip')
    with ThreadPoolExecutor(max_workers=args.parallel) as executor:
        futures = {
            executor.submit(run_question, i, r, llm, model, args.timeout * 60, run_dir,
                            version, date_run, model_reasoning_effort, progress, logger,
                            keep_envs, permission_mode, resume and resume_clean_workspace): i
            for i, r in questions
        }
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                idx = futures[future]
                logger.exception(f"Error at {idx}: {e}")
                if "No pricing configured for model" in str(e):
                    # Fatal config issue: stop all remaining work immediately.
                    request_shutdown()
                    cleanup_all_processes()
                    cleanup_all_conda_envs(logger)
                    raise
                # Update progress for unhandled exceptions
                with progress['lock']:
                    progress['completed'] += 1
                    progress['errors'] += 1

    logger.info("-" * 80)
    total_cost = progress.get('total_cost', 0.0)
    logger.info(f"Done! OK: {progress['successful']} | Errors: {progress['errors']} | Total Cost: ${total_cost:.4f}")
    if progress['errors'] > 0:
        logger.info(f"Retry: python run_benchmark.py run --llm {llm} --resume {os.path.basename(run_dir)}")


# ============================================================================
# RUN-ALL COMMAND
# ============================================================================

def cmd_run_all(args) -> None:
    """Run benchmark with all LLMs and merge."""
    llms = [(name, provider.default_model) for name, provider in LLM_PROVIDERS.items()]

    print("=" * 80)
    print(f"Running all LLMs: {', '.join(name for name, _ in llms)}")
    print("=" * 80)

    print("\nChecking CLIs...")
    available = []
    for llm, model in llms:
        ok, msg, ver = check_llm_installed(llm)
        print(f"  {'[OK]' if ok else '[ERR]'} {llm}: {msg}")
        if ok:
            available.append((llm, model))

    if not available:
        print("\nNo CLIs available.")
        return

    success, failed = [], []
    for i, (llm, model) in enumerate(available, 1):
        print(f"\n{'#'*80}\n# [{i}/{len(available)}] {llm}/{model}\n{'#'*80}\n")
        run_args = argparse.Namespace(
            llm=llm, model=model, input=args.input, parallel=args.parallel,
            timeout=args.timeout, results_dir=args.results_dir,
            resume=getattr(args, 'resume', None),
            keep_envs=getattr(args, 'keep_envs', False),
            resume_clean_workspace=getattr(args, 'resume_clean_workspace', False),
            model_reasoning_effort=getattr(args, 'model_reasoning_effort', None),
            reverse=getattr(args, 'reverse', False),
            exclude=getattr(args, 'exclude', [])
        )
        try:
            cmd_run(run_args)
            success.append((llm, model))
        except Exception as e:
            print(f"ERROR: {e}")
            failed.append((llm, model))

    print(f"\n{'#'*80}\n# Merging\n{'#'*80}\n")
    cmd_merge(argparse.Namespace(runs_dir=args.results_dir, input=args.input, output=args.output))
    print(f"\n{'='*80}\nDone! OK: {len(success)} | Failed: {len(failed)}\nOutput: {args.output}")


# ============================================================================
# MERGE COMMAND
# ============================================================================

def cmd_merge(args) -> None:
    """Merge results from multiple runs."""
    if not os.path.exists(args.runs_dir):
        print(f"No runs directory: {args.runs_dir}")
        return

    run_dirs = [os.path.join(args.runs_dir, d) for d in os.listdir(args.runs_dir)
                if os.path.isdir(os.path.join(args.runs_dir, d))
                and os.path.exists(os.path.join(args.runs_dir, d, "run_metadata.json"))]

    if not run_dirs:
        print(f"No runs found in {args.runs_dir}")
        return

    # Load metadata once so we can report input mismatches clearly.
    run_meta = []
    for run_dir in sorted(run_dirs):
        with open(os.path.join(run_dir, "run_metadata.json")) as f:
            meta = json.load(f)
        run_meta.append((run_dir, meta))

    base_input_abs = os.path.abspath(args.input)
    meta_inputs = sorted({m.get("input_csv") for _, m in run_meta if m.get("input_csv")})
    if meta_inputs:
        meta_input_abs = sorted({os.path.abspath(p) for p in meta_inputs})
        if base_input_abs not in meta_input_abs:
            print("WARNING: merge base CSV does not match run metadata input CSV.")
            print(f"  merge --input: {args.input}")
            print(f"  run input_csv values: {', '.join(meta_inputs)}")
            if len(meta_inputs) == 1:
                print(f"  Hint: rerun merge with `-i {meta_inputs[0]}`")

    # Keep identifiers and base fields literal (e.g. "001" and "NA").
    df = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    print(f"Base: {args.input} ({len(df)} questions)")

    # Track costs and question counts per run
    run_costs = {}
    run_question_counts = {}

    for run_dir, meta in run_meta:
        llm, model = meta['llm'], meta['model']
        harness = meta.get('harness', 'native')
        harness_tag = f"_{harness}" if harness and harness != "native" else ""
        print(f"  {llm}/{model} (harness: {harness}): {meta['timestamp']}")

        prefix = f"{llm}{harness_tag}_{model}_{meta['timestamp']}"
        ans_col = f"answer_{prefix}"
        time_col = f"time_seconds_{prefix}"
        cost_col = f"cost_usd_{prefix}"
        input_tokens_col = f"input_tokens_{prefix}"
        output_tokens_col = f"output_tokens_{prefix}"
        df[ans_col], df[time_col], df[cost_col] = None, None, None
        df[input_tokens_col], df[output_tokens_col] = None, None

        # Initialize cost and question tracking for this run
        run_costs[prefix] = 0.0
        run_question_counts[prefix] = 0
        missing_count = 0
        total_result_files = 0

        questions_dir = os.path.join(run_dir, "questions")
        if not os.path.exists(questions_dir):
            continue
        for qid_dir in os.listdir(questions_dir):
            result_path = os.path.join(questions_dir, qid_dir, "result.json")
            if not os.path.exists(result_path):
                continue
            total_result_files += 1
            with open(result_path) as f:
                data = json.load(f)

            # Match by question_id, not idx (to handle CSV changes between runs)
            question_id = data['question_id']
            if isinstance(question_id, int) and not isinstance(question_id, bool):
                question_id = str(question_id)
            matching_rows = df[df['question_id'] == question_id]

            if len(matching_rows) == 0:
                print(f"  WARNING: Question '{question_id}' not found in base CSV, skipping")
                missing_count += 1
                continue

            idx = matching_rows.index[0]
            df.at[idx, ans_col] = data['output']['answer']
            df.at[idx, time_col] = data['execution']['elapsed_time']
            df.at[idx, cost_col] = data['cost']['total_usd']
            df.at[idx, input_tokens_col] = data['usage']['input_tokens']
            df.at[idx, output_tokens_col] = data['usage']['output_tokens'] + data['usage'].get('thinking_tokens', 0)

            # Track total cost and question count for this run
            run_costs[prefix] += data['cost']['total_usd']
            run_question_counts[prefix] += 1

        if total_result_files > 0 and run_question_counts[prefix] == 0:
            run_input = meta.get('input_csv')
            msg = f"  WARNING: 0/{total_result_files} questions from {prefix} matched the base CSV."
            if run_input:
                msg += f" (run input_csv: {run_input})"
            print(msg)
        elif missing_count > 0:
            print(f"  WARNING: {missing_count}/{total_result_files} questions from {prefix} were missing in base CSV.")

    # Determine separator based on output file extension
    sep = '\t' if args.output.endswith('.tsv') else ','
    df.to_csv(args.output, index=False, sep=sep, quoting=csv.QUOTE_MINIMAL)
    print(f"Saved: {args.output}")

    # Print cost summary
    if run_costs:
        print("\n" + "=" * 80)
        print("COST SUMMARY")
        print("=" * 80)
        print(f"  {'Model':40} {'Questions':>10} {'Cost':>12}")
        print("-" * 80)
        total_cost = 0.0
        total_questions = 0
        for prefix in sorted(run_costs.keys()):
            cost = run_costs[prefix]
            count = run_question_counts[prefix]
            print(f"  {prefix:40} {count:10} ${cost:10.4f}")
            total_cost += cost
            total_questions += count
        print("-" * 80)
        print(f"  {'TOTAL':40} {total_questions:10} ${total_cost:10.4f}")
        print("=" * 80)


# ============================================================================
# PREPARE COMMAND
# ============================================================================

# Required columns in the xlsx file (must be present)
XLSX_REQUIRED_COLUMNS = ['question_id', 'question', 'file_paths']

# Optional columns in the xlsx file (used if present)
XLSX_OPTIONAL_COLUMNS = ['curator_name', 'domain', 'date_added', 'curator_difficulty_rating']

# Column mapping from xlsx column names to output CSV column names
XLSX_COLUMN_MAPPING = {
    'question_id': 'question_id',       # Required: Unique identifier for each question
    'question': 'question',             # Required: The question text to send to the LLM
    'file_paths': 'file_paths',         # Required: Comma-separated file paths for LLM access
    'curator_name': 'curator_name',     # Optional: Name of the person who created the question
    'domain': 'domain',                 # Optional: Domain category (e.g., Genomics, Transcriptomics)
    'date_added': 'date_added',         # Optional: Date the question was added
    'curator_difficulty_rating': 'difficulty',  # Optional: Difficulty rating (1-5)
}


def cmd_prepare(args) -> None:
    """Convert xlsx to benchmark CSV.

    The xlsx file must contain the following columns (row 2 is the header row):

    Required columns:
        - question_id: Unique identifier for each question
        - question: The question text to send to the LLM
        - file_paths: Comma-separated file paths for LLM access

    Optional columns:
        - curator_name: Name of the person who created the question
        - domain: Domain category (e.g., Genomics, Transcriptomics)
        - date_added: Date the question was added
        - curator_difficulty_rating: Difficulty rating (1-5), mapped to 'difficulty' in output
    """
    print(f"Preparing: {args.input} -> {args.output}")

    if not os.path.exists(args.input):
        print(f"ERROR: {args.input} not found")
        return

    try:
        df = pd.read_excel(args.input, sheet_name=args.sheet, header=1)
    except Exception as e:
        print(f"ERROR: {e}")
        return

    # Validate required columns are present
    missing_columns = [col for col in XLSX_REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Missing required columns in xlsx file: {missing_columns}. "
            f"Required columns are: {XLSX_REQUIRED_COLUMNS}. "
            f"Found columns: {list(df.columns)}"
        )

    cols = {k: v for k, v in XLSX_COLUMN_MAPPING.items() if k in df.columns}
    df_out = df[list(cols.keys())].rename(columns=cols)

    if 'question_id' in df_out.columns:
        df_out = df_out[df_out['question_id'].notna() & (df_out['question_id'] != '')]

        # Check for duplicate question_ids and make them unique
        duplicates = df_out[df_out.duplicated('question_id', keep=False)]
        if len(duplicates) > 0:
            print("\nWARNING: Duplicate question_ids found!")
            print("=" * 80)
            dup_ids = duplicates['question_id'].unique()
            rename_count = 0

            for qid in dup_ids:
                dup_mask = df_out['question_id'] == qid
                dup_indices = df_out[dup_mask].index.tolist()
                print(f"\n  question_id: {qid}")
                print(f"  Appears {len(dup_indices)} times at rows: {[i + 2 for i in dup_indices]}")

                # Keep first occurrence, add suffix to others
                for i, idx in enumerate(dup_indices[1:], start=2):
                    new_id = f"{qid}-dup{i}"
                    df_out.at[idx, 'question_id'] = new_id
                    print(f"    Renamed row {idx + 2}: {qid} -> {new_id}")
                    rename_count += 1

            print("\n" + "=" * 80)
            print(f"Made {rename_count} question_ids unique by adding suffixes")
    if 'question' in df_out.columns:
        df_out['question'] = df_out['question'].astype(str).str.strip().str.replace(r'\s+', ' ', regex=True)
        df_out = df_out[df_out['question'].notna() & (df_out['question'] != '') & (df_out['question'] != 'nan')]

    # Resolve file paths
    if 'file_paths' in df_out.columns:
        resolved = []
        for _, row in df_out.iterrows():
            fp = row.get('file_paths')
            if not fp or pd.isna(fp):
                resolved.append(None)
                continue
            paths = []
            for p in str(fp).split(','):
                p = p.strip()
                if not p:
                    continue
                if not os.path.isabs(p):
                    if args.data_dir is None:
                        raise SystemExit(
                            f"ERROR: --data-dir is required for relative file path {p!r} "
                            f"in question {row['question_id']!r}"
                        )
                    p = os.path.abspath(os.path.join(args.data_dir, p))
                paths.append(os.path.normpath(p))
            resolved.append(', '.join(paths) if paths else None)
        df_out['file_paths'] = resolved

    # Verify all file paths exist on disk
    if not args.no_verify_files and 'file_paths' in df_out.columns:
        missing = []
        for _, row in df_out.iterrows():
            fp = row.get('file_paths')
            if not fp or pd.isna(fp):
                continue
            for p in str(fp).split(','):
                p = p.strip()
                if p and not os.path.exists(p):
                    missing.append(p)
        if missing:
            print(f"ERROR: {len(missing)} file(s) not found:")
            for p in missing:
                print(f"  {p}")
            sys.exit(1)

    df_out.to_csv(args.output, index=False)
    print(f"Saved {len(df_out)} questions")

    if not args.keep:
        os.remove(args.input)
        print(f"Deleted: {args.input}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    # Set up signal handlers for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    parser = argparse.ArgumentParser(description="Benchmark Runner")
    subparsers = parser.add_subparsers(dest="command")

    # Prepare
    p = subparsers.add_parser("prepare", help="Convert xlsx to CSV")
    p.add_argument("-i", "--input", default="questions.xlsx")
    p.add_argument("-o", "--output", default="benchmark.csv")
    p.add_argument("-s", "--sheet", default="benchmark")
    p.add_argument("--data-dir", help="Base directory for relative file paths in the workbook")
    p.add_argument("--no-verify-files", action="store_true", help="Skip checking that file_paths exist on disk")
    p.add_argument("--keep", action="store_true")

    # Run
    p = subparsers.add_parser("run", help="Run benchmark with one LLM")
    p.add_argument("--llm", choices=list(LLM_PROVIDERS.keys()), default="claude")
    p.add_argument("-m", "--model", help="Model name(s), comma-separated for multiple (e.g., opus-4-6,sonnet-4-5)")
    p.add_argument("--harness", choices=["native"], default="native",
                   help="Use the provider's own CLI (default)")
    p.add_argument("-i", "--input", default="benchmark.csv")
    p.add_argument("-n", "--parallel", type=int, default=5)
    p.add_argument("-t", "--timeout", type=int, default=120, help="Timeout per question (minutes)")
    p.add_argument("--results-dir", default="benchmark_runs")
    p.add_argument("--resume", type=str, default=None, metavar="RUN_NAME",
                   help="Resume a specific run by folder name (e.g., claude_opus-4-6_20260329_120000)")
    p.add_argument("--resume-clean-workspace", action="store_true",
                   help="With --resume, remove each rerun question workspace before execution")
    p.add_argument("--keep-envs", action="store_true", help="Keep cloned conda envs after completion (for debugging)")
    p.add_argument("--model-reasoning-effort", default=None,
                   help="Reasoning effort (required for claude/codex with native harness. Claude: low|medium|high|max; Codex: none|low|medium|high|xhigh|max)")
    p.add_argument("--permission-mode", default="skip", choices=["default", "acceptEdits", "dontAsk", "skip"],
                   help="Permission mode: skip (bypass all, default), default (prompt), acceptEdits (auto-accept edits), dontAsk (auto-deny)")
    p.add_argument("--reverse", action="store_true", help="Run questions in reverse order")
    p.add_argument("--exclude", nargs="+", default=[], help="Question IDs to exclude (e.g., --exclude q1 q2 q3)")

    # Merge
    p = subparsers.add_parser("merge", help="Merge results")
    p.add_argument("--runs-dir", default="benchmark_runs")
    p.add_argument("-i", "--input", default="benchmark.csv")
    p.add_argument("-o", "--output", default="benchmark_results.csv")

    # Run-all
    p = subparsers.add_parser("run-all", help="Run all LLMs and merge")
    p.add_argument("-i", "--input", default="benchmark.csv")
    p.add_argument("-o", "--output", default="benchmark_results.csv")
    p.add_argument("-n", "--parallel", type=int, default=5)
    p.add_argument("-t", "--timeout", type=int, default=120, help="Timeout per question (minutes)")
    p.add_argument("--results-dir", default="benchmark_runs")
    p.add_argument("--resume", type=str, default=None, metavar="RUN_NAME",
                   help="Resume a specific run by folder name (e.g., claude_opus-4-6_20260329_120000)")
    p.add_argument("--resume-clean-workspace", action="store_true",
                   help="With --resume, remove each rerun question workspace before execution")
    p.add_argument("--keep-envs", action="store_true", help="Keep cloned conda envs after completion")
    p.add_argument("--model-reasoning-effort", default=None,
                   help="Reasoning effort (required for claude/codex. Claude: low|medium|high|max; Codex: none|low|medium|high|xhigh|max)")
    p.add_argument("--permission-mode", default="skip", choices=["default", "acceptEdits", "dontAsk", "skip"],
                   help="Permission mode: skip (bypass all, default), default (prompt), acceptEdits (auto-accept edits), dontAsk (auto-deny)")
    p.add_argument("--reverse", action="store_true", help="Run questions in reverse order")
    p.add_argument("--exclude", nargs="+", default=[], help="Question IDs to exclude (e.g., --exclude q1 q2 q3)")

    args = parser.parse_args()
    cmds = {"prepare": cmd_prepare, "run": cmd_run, "merge": cmd_merge, "run-all": cmd_run_all}
    if args.command in cmds:
        cmds[args.command](args)
    else:
        parser.print_help()
