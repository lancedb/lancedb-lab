"""Train a question router on a LanceDB table, end to end.

The pipeline (the same five stages as the deck):

  1 LOAD     SQuAD v2 into the table `training_squad`: 10,000 rows in batches,
             then a late delivery of 1,873 rows upserted with merge_insert on `id`.
  2 PREPARE  two columns computed by the engine with SQL add_columns:
             num_answers and is_validation (a stable 80/20 split on id);
             the label (0..34) was attached at ingest from <table>_labels.
             The version is then tagged `train-v1`.
  3 READ     every run opens the table at tag `train-v1`: same rows, same split.
  4 STREAM   StreamingDataset -> StreamingDataLoader -> a small PyTorch MLP that
             predicts which Wikipedia article a question is about: 35 articles in
             the default corpus, 477 with --corpus full (142,192 questions).
  5 SCALE    the same script runs on one process, with DataLoader workers, or on
             several ranks with torchrun; the loader position is checkpointed with
             the model, and predictions are written back to a LanceDB table.
  6 ASK      --ask: embed a new question with the dataset's model, let the trained
             router name the article, and show the closest questions in the table.

Examples
    python train.py --prepare                      # build the table once (step 1 and 2)
    python train.py --epochs 5                     # train, evaluate, write predictions
    python train.py --epochs 5 --max-steps 40      # stop early, as if the job died...
    python train.py --epochs 5 --resume            # ...and carry on from the checkpoint
    python train.py --epochs 5 --num-workers 2     # DataLoader workers (forkserver)
    python train.py --epochs 5 --ranks 2           # two ranks on this machine (CPU, gloo)
    torchrun --nproc_per_node 2 train.py --epochs 5   # the same, started by torchrun
    python train.py --ask "Who designed the Eiffel Tower?"   # route a new question
    python train.py --ask                          # ...or type questions one by one
    python train.py --corpus full --epochs 10 --ask "Who designed the Eiffel Tower?"
                                                   # 477 articles: table training_squad_full

Connection: the LANCEDB_* variables from the README select your Enterprise cluster;
without them the script uses a local folder (work/lancedb). Nothing else changes.
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("LANCEDB_LOG", "error")

import numpy as np                    # noqa: E402
import pyarrow as pa                  # noqa: E402
import torch                          # noqa: E402
import torch.distributed as dist      # noqa: E402
from lancedb.index import BTree                                       # noqa: E402
from lancedb.streaming import StreamingDataLoader, StreamingDataset   # noqa: E402

import training_data as td            # noqa: E402

TAG = "train-v1"                      # the table version every training run reads
COLUMNS = ["vector", "label"]         # projection: only these columns leave LanceDB
HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------- 1 LOAD + 2 PREPARE
def with_labels(data: pa.Table, titles):
    """Attach the class number (0..n-1) of each row's article: labels are set at ingest."""
    index = {t: i for i, t in enumerate(titles)}
    return data.append_column("label", pa.array([index[t] for t in data["title"].to_pylist()], pa.int32()))


LATE_ROWS = 1_873                     # the last rows arrive later and are upserted


def build_table(db, name, log=print, corpus="small"):
    """Load the raw rows, add the training columns and tag the version. Safe to re-run."""
    data = td.load_corpus(corpus)
    titles = sorted(set(data["title"].to_pylist()))
    db.create_table(f"{name}_labels", pa.table({"label": pa.array(range(len(titles)), pa.int32()),
                                                "title": titles}), mode="overwrite")
    data = with_labels(data, titles)
    first, late = data.slice(0, data.num_rows - LATE_ROWS), data.slice(data.num_rows - LATE_ROWS)

    t0 = time.perf_counter()
    batch_rows = 2_000 if corpus == "small" else 20_000
    tbl = td.create_training_table(db, name, data=first, batch_rows=batch_rows)   # in batches
    log(f"1 LOAD     {tbl.count_rows():,} rows in {time.perf_counter() - t0:.1f}s; "
        f"{len(titles)} labels in '{name}_labels'")

    tbl.create_index("id", config=BTree(), replace=True)            # index the merge key
    (tbl.merge_insert("id")                                         # idempotent upsert
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute(late))
    log(f"           late delivery upserted: {tbl.count_rows():,} rows, version {tbl.version}")

    tbl.add_columns({                                               # SQL, evaluated by the engine
        "num_answers": "array_length(answers)",                     # 0 = unanswerable
        "is_validation": "id % 5 = 0",                              # stable 80/20 split
    })
    if TAG in tbl.tags.list():
        tbl.tags.update(TAG, tbl.version)
    else:
        tbl.tags.create(TAG, tbl.version)
    log(f"2 PREPARE  num_answers and is_validation added; version {tbl.version} tagged '{TAG}'")
    return tbl


def open_pinned(name):
    """3 READ: open the table at the tagged version, whatever was written since."""
    tbl = td.connect_cluster().open_table(name)
    tbl.checkout(TAG)
    return tbl


def titles_of(db, name):
    rows = db.open_table(f"{name}_labels").search().limit(1000).to_arrow().sort_by("label")
    return rows["title"].to_pylist()


# ---------------------------------------------------------------- 4 STREAM
def to_tensors(batch: pa.RecordBatch):
    """transform=: one pyarrow RecordBatch in, a list of samples out (vectorised)."""
    x = torch.from_numpy(batch["vector"].flatten().to_numpy().reshape(batch.num_rows, -1).copy())
    y = torch.from_numpy(batch["label"].to_numpy().astype(np.int64))
    return [{"x": a, "y": b} for a, b in zip(x, y)]


def reopen(name):
    """connection_factory=: each DataLoader worker reopens the table from the environment,
    so no connection or API key is pickled into the workers."""
    return open_pinned(name)


def where(split, answerable_only=True):
    rows = "is_validation" if split == "validation" else "NOT is_validation"
    return rows + (" AND num_answers > 0" if answerable_only else "")


def make_dataset(tbl, split, args, rank, world, epoch=0, shuffle=True):
    return StreamingDataset(
        tbl,
        columns=COLUMNS,
        filter=where(split, not args.all_questions),   # runs before the rows are split
        transform=to_tensors,
        shuffle=shuffle,
        shuffle_seed=args.seed,                        # seed + epoch: a new, repeatable order
        epoch=epoch,
        num_splits=args.num_splits,                    # fixed, so any world size reads the same plan
        rank=rank,
        world_size=world,
        connection_factory=reopen,
    )


def make_loader(ds, batch_size, num_workers):
    kwargs = dict(batch_size=batch_size, num_workers=num_workers)
    if num_workers:
        kwargs["multiprocessing_context"] = "forkserver"   # never fork: LanceDB uses threads
    return StreamingDataLoader(ds, **kwargs)


class Router(torch.nn.Module):
    def __init__(self, dim, n_classes, hidden):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim, hidden), torch.nn.ReLU(), torch.nn.Dropout(0.2),
            torch.nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------- 5 SCALE
def init_distributed():
    """torchrun sets WORLD_SIZE / RANK; a plain `python train.py` is rank 0 of 1."""
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("gloo")             # CPU backend; use nccl on GPUs
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def all_sum(*values):
    t = torch.tensor(values, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(t)
    return t.tolist()


@torch.no_grad()
def evaluate(model, tbl, args, rank, world, keep=False):
    """Accuracy on the validation split, each rank scoring its own share."""
    model.eval()
    ds = make_dataset(tbl, "validation", args, rank, world, shuffle=False)
    hits = total = 0
    preds = []
    for b in make_loader(ds, 512, 0):
        prob = torch.softmax(model(b["x"]), dim=1)
        conf, pred = prob.max(1)
        hits += (pred == b["y"]).sum().item()
        total += len(pred)
        if keep:
            preds.append((pred, conf, b["y"]))
    model.train()
    hits, total = all_sum(hits, total)
    return hits / max(total, 1), int(total), preds


def checkpoint_path(args, rank):
    return Path(args.checkpoint_dir) / f"rank{rank}.pt"


def save_checkpoint(args, rank, model, opt, ds, epoch, step, epoch_done, titles, version):
    path = checkpoint_path(args, rank)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": (model.module if hasattr(model, "module") else model).state_dict(),
        "optimizer": opt.state_dict(),
        "dataset": None if epoch_done else ds.state_dict(),   # the loader's position
        "epoch": epoch, "step": step, "epoch_done": epoch_done,
        "titles": titles, "table_tag": TAG, "table_version": version,
        "world_size": args.world_size, "num_splits": args.num_splits,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)                                     # never leave half a checkpoint


def write_predictions(db, name, tbl, model, args, rank, world, titles):
    """Score the validation rows and write them to <table>_predictions (rank 0 writes)."""
    model.eval()
    ds = StreamingDataset(tbl, columns=["id", "vector", "label"], filter=where("validation", False),
                          shuffle=False, transform=_with_id, num_splits=args.num_splits,
                          rank=rank, world_size=world, connection_factory=reopen)
    rows = []
    with torch.no_grad():
        for b in make_loader(ds, 512, 0):
            prob = torch.softmax(model(b["x"]), dim=1)
            conf, pred = prob.max(1)
            rows += list(zip(b["id"].tolist(), pred.tolist(), conf.tolist(), b["y"].tolist()))
    if dist.is_initialized():
        gathered = [None] * world
        dist.all_gather_object(gathered, rows)
        rows = [r for part in gathered for r in part]
    if rank != 0:
        return None
    ids, pred, conf, label = map(list, zip(*rows))
    out = pa.table({
        "id": pa.array(ids, pa.int64()),
        "pred_label": pa.array(pred, pa.int32()),
        "pred_title": pa.array([titles[p] for p in pred]),
        "confidence": pa.array(conf, pa.float32()),
        "correct": pa.array([p == y for p, y in zip(pred, label)]),
        "table_version": pa.array([tbl.version] * len(ids), pa.int64()),
    })
    return db.create_table(f"{name}_predictions", out, mode="overwrite")


def _with_id(batch: pa.RecordBatch):
    samples = to_tensors(batch)
    for s, i in zip(samples, batch["id"].to_pylist()):
        s["id"] = i
    return samples


# ---------------------------------------------------------------- 6 ASK
def load_router(path):
    saved = torch.load(path, weights_only=False)
    hidden = saved["model"]["net.0.weight"].shape[0]
    model = Router(td.DIM, len(saved["titles"]), hidden)
    model.load_state_dict(saved["model"])
    return model.eval(), saved


def ask(args, name, questions):
    """Route questions the model has never seen: which article is each one about?"""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        raise SystemExit("--ask embeds your question with the dataset's model: "
                         "pip install sentence-transformers")
    path = Path(args.checkpoint_dir) / "router.pt"
    model, saved = load_router(path)
    titles = saved["titles"]
    tbl = open_pinned(name)
    print(f"6 ASK      router from {path} (table version {saved['table_version']}, "
          f"tag '{saved['table_tag']}'), {len(titles)} articles")
    interactive = not questions
    if interactive:
        print("           type a question, or an empty line to stop")
    while True:
        if interactive:
            try:
                q = input("\nquestion> ").strip()
            except EOFError:
                break
            if not q:
                break
        elif questions:
            q = questions.pop(0)
        else:
            break
        vec = td.embed_query(q)                                          # same model as the table
        with torch.no_grad():
            prob = torch.softmax(model(torch.tensor([vec])), dim=1)[0]
        top = prob.topk(min(args.top_k, len(titles)))
        print(f"\nQ: {q}")
        for rank_, (p_, i) in enumerate(zip(top.values.tolist(), top.indices.tolist()), 1):
            bar = "#" * round(p_ * 20)
            print(f"   {rank_}. {titles[i]:<40} {p_:6.1%}  {bar}")
        if top.values[0] < 0.4:
            print("   low confidence: the question is probably not about one of the "
                  f"{len(titles)} articles the model knows")
        near = (tbl.search(vec).select(["question", "title"]).limit(3).to_arrow())   # evidence
        print("   closest questions in the table:")
        if near["_distance"][0].as_py() > 0.8:
            print("     (none is close: treat the answer above with care)")
        for nq, nt, d in zip(near["question"].to_pylist(), near["title"].to_pylist(),
                             near["_distance"].to_pylist()):
            print(f"     - {nq!r}  [{nt}, distance {d:.2f}]")


# ---------------------------------------------------------------- main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", default=None, help="table name (default: training_squad[_LAB_USER])")
    p.add_argument("--prepare", action="store_true", help="(re)build the table, then exit")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256, help="global batch, across all ranks")
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--corpus", choices=["small", "full"], default="small",
                   help="small: 35 articles, 11,873 questions (default); full: 477 articles, "
                        "142,192 questions, in its own table <table>_full")
    p.add_argument("--hidden", type=int, default=None, help="hidden units (default 256; 1024 with --corpus full)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-splits", type=int, default=8,
                   help="fixed; must be a multiple of world size x max(1, num workers)")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--all-questions", action="store_true", help="also train on unanswerable questions")
    p.add_argument("--checkpoint-dir", default=None,
                   help="default work/checkpoints, or work/checkpoints_full with --corpus full")
    p.add_argument("--checkpoint-every", type=int, default=20, help="steps between checkpoints")
    p.add_argument("--max-steps", type=int, default=0, help="stop after N steps (simulates a crash)")
    p.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    p.add_argument("--ask", nargs="*", metavar="QUESTION", default=None,
                   help="predict the article of each QUESTION with the saved model (trains first "
                        "if there is none); with no QUESTION, read questions from the keyboard")
    p.add_argument("--top-k", type=int, default=3, help="articles shown per question with --ask")
    p.add_argument("--ranks", type=int, default=1,
                   help="start N local ranks yourself (env://, CPU), instead of torchrun")
    return p.parse_args(argv)


def launch_ranks(n, argv):
    """--ranks N: start N copies of this script on this machine, as torchrun would.
    Rank 0 prints here; the others log to work/logs/rank<N>.log."""
    import subprocess
    logs = HERE / "work" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    argv = [a for i, a in enumerate(argv) if a != "--ranks" and (i == 0 or argv[i - 1] != "--ranks")]
    argv = [a for a in argv if not a.startswith("--ranks=")]
    procs = []
    for rank in range(n):
        env = dict(os.environ, MASTER_ADDR="127.0.0.1", MASTER_PORT=os.environ.get("MASTER_PORT", "29533"),
                   WORLD_SIZE=str(n), RANK=str(rank), LOCAL_RANK=str(rank))
        out = None if rank == 0 else open(logs / f"rank{rank}.log", "w")
        procs.append(subprocess.Popen([sys.executable, __file__, *argv], env=env, stdout=out, stderr=out))
    return max(p.wait() for p in procs)


def main(argv=None):
    args = parse_args(argv)
    if args.ask is not None and (args.ranks > 1 or int(os.environ.get("WORLD_SIZE", "1")) > 1):
        raise SystemExit("--ask runs on one process: drop --ranks / torchrun")
    if args.ranks > 1 and "WORLD_SIZE" not in os.environ:
        rc = launch_ranks(args.ranks, sys.argv[1:] if argv is None else list(argv))
        if rc:
            raise SystemExit(f"a rank failed (exit code {rc}): see work/logs/")
        return
    full = args.corpus == "full"
    name = args.table or td.table_name("full" if full else "")
    args.hidden = args.hidden or (1024 if full else 256)
    args.checkpoint_dir = args.checkpoint_dir or str(HERE / "work" / ("checkpoints_full" if full else "checkpoints"))
    rank, world = init_distributed()
    args.world_size = world
    log = print if rank == 0 else (lambda *a, **k: None)
    db = td.connect_cluster()

    if args.prepare or name not in db.list_tables().tables:
        if rank == 0:
            build_table(db, name, log, args.corpus)
        if dist.is_initialized():
            dist.barrier()
        if args.prepare:
            return

    router = Path(args.checkpoint_dir) / "router.pt"
    if args.ask is not None and router.exists():
        return ask(args, name, list(args.ask))                         # model already built

    per_worker = world * max(1, args.num_workers)
    if args.num_splits % per_worker or args.batch_size % args.num_splits:
        raise SystemExit(f"--num-splits {args.num_splits} must be a multiple of world size x workers "
                         f"({per_worker}), and --batch-size {args.batch_size} a multiple of --num-splits")

    tbl = open_pinned(name)                                           # 3 READ
    titles = titles_of(db, name)
    log(f"3 READ     '{name}' at tag '{TAG}' (version {tbl.version}), {len(titles)} classes; "
        f"rank {rank} of {world}, {args.num_workers} workers, num_splits={args.num_splits}")

    torch.manual_seed(args.seed)
    model = Router(td.DIM, len(titles), args.hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    start_epoch, step, ckpt = 0, 0, None
    if args.resume and checkpoint_path(args, rank).exists():
        ckpt = torch.load(checkpoint_path(args, rank), weights_only=False)
        if (ckpt["world_size"], ckpt["num_splits"]) != (world, args.num_splits):
            raise SystemExit("resume with the same world size and --num-splits as the checkpoint")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + (1 if ckpt["epoch_done"] else 0)
        step = ckpt["step"]
        log(f"           resumed at epoch {ckpt['epoch']}, step {step} "
            f"({'epoch finished' if ckpt['epoch_done'] else 'mid-epoch'})")
    if dist.is_initialized():
        model = torch.nn.parallel.DistributedDataParallel(model)

    steps_this_run = 0
    for epoch in range(start_epoch, args.epochs):                     # 4 STREAM
        ds = make_dataset(tbl, "train", args, rank, world, epoch=epoch)
        if ckpt is not None and not ckpt["epoch_done"] and epoch == ckpt["epoch"]:
            ds.load_state_dict(ckpt["dataset"])                       # skip what was already seen
        loader = make_loader(ds, args.batch_size // world, args.num_workers)
        t0, seen, loss_sum = time.perf_counter(), 0, 0.0
        for b in loader:
            loss = torch.nn.functional.cross_entropy(model(b["x"]), b["y"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            steps_this_run += 1
            seen += len(b["y"])
            loss_sum += loss.item() * len(b["y"])
            if step % args.checkpoint_every == 0:
                save_checkpoint(args, rank, model, opt, ds, epoch, step, False, titles, tbl.version)
            if args.max_steps and steps_this_run >= args.max_steps:
                save_checkpoint(args, rank, model, opt, ds, epoch, step, False, titles, tbl.version)
                log(f"           stopped after {steps_this_run} steps (epoch {epoch}, step {step}): "
                    f"checkpoint in {args.checkpoint_dir}; run again with --resume")
                return
        save_checkpoint(args, rank, model, opt, ds, epoch, step, True, titles, tbl.version)
        seen_all, loss_all = all_sum(seen, loss_sum)
        acc, n_val, _ = evaluate(model, tbl, args, rank, world)
        log(f"4 STREAM   epoch {epoch}: {int(seen_all):,} rows, loss {loss_all / max(seen_all, 1):.3f}, "
            f"val acc {acc:.3f} on {n_val:,}, {time.perf_counter() - t0:.1f}s "
            f"(fetch {ds.fetch_time:.2f}s, transform {ds.transform_time:.2f}s)")

    core = model.module if hasattr(model, "module") else model
    preds = write_predictions(db, name, tbl, core, args, rank, world, titles)
    if rank == 0:
        torch.save({"model": core.state_dict(), "titles": titles, "table_tag": TAG,
                    "table_version": tbl.version}, Path(args.checkpoint_dir) / "router.pt")
        n_ok = preds.count_rows("correct")
        log(f"5 SCALE    predictions for {preds.count_rows():,} validation questions in "
            f"'{preds.name}' ({n_ok:,} correct, all questions incl. unanswerable); "
            f"model in {Path(args.checkpoint_dir) / 'router.pt'}")
    if dist.is_initialized():
        dist.destroy_process_group()
    if args.ask is not None and rank == 0:
        ask(args, name, list(args.ask))                                # 6 ASK, after the build


if __name__ == "__main__":
    main()
    # Exit straight away: with DataLoader workers (forkserver), interpreter shutdown can
    # wait on idle worker and LanceDB background threads. Everything is saved by now.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
