"""Shared by bench.py (FireANTs) and ants_bench.py (ANTs): arguments, data pairs, staging, per-pair JSON log with
resume, provenance, and the timing loop. Nothing here imports torch/ANTs/ITK at module load, so each script can fix
the thread count first."""
import argparse, os, sys, json, socket, glob, re, shutil, tempfile, platform, datetime

DATASETS = ["mgh10", "cumc12", "ibsr18", "lpba40"]
SCRIPT = {"mgh10": "test_mgh10.py", "cumc12": "test_cumc12.py", "ibsr18": "test_ibsr.py", "lpba40": "test_lpba40.py"}


def parser(methods, description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--dataset", required=True, choices=DATASETS,
                   help="ibsr18 = NITRC IBSR_V2.0_nifti_stripped (ana_strip, seg_ana), as read by test_ibsr.py")
    p.add_argument("--method", required=True, choices=methods)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--threads", type=int, default=32, help="CPU threads for every CPU method (the scripts use 32)")
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pair-start", type=int, default=0, help="block of the sorted pair list: start index (inclusive)")
    p.add_argument("--pair-end", type=int, default=-1, help="block end index (exclusive); -1 = to the end")
    p.add_argument("--tag", default="", help="log file suffix (e.g. block id) so parallel jobs never share a file")
    p.add_argument("--init", default="com", choices=["com", "none"],
                   help="untimed start: 'com' = centre-of-mass translation; 'none' = identity, as the scripts")
    return p


def set_threads(n):
    for v in ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
        os.environ[v] = str(n)  # before ITK/torch load


def pairs_for(dataset, root):
    """{(i, j): (fixed, moving)} image pairs and the matching label pairs; i, j are 0-based subject indices."""
    def numbered(files):
        return sorted(files, key=lambda f: int(re.findall(r"\d+", os.path.basename(f))[0]))
    if dataset == "lpba40":  # Klein's LPBA40: l{j}_to_l{i} = subject j rigidly registered into subject i's space
        img = lambda i, j: os.path.join(root, "LPBA40", "LPBA40_rigidly_registered_pairs", f"l{j+1}_to_l{i+1}.img")
        lab = lambda i, j: os.path.join(root, "LPBA40", "LPBA40_rigidly_registered_label_pairs", f"l{j+1}_to_l{i+1}.img")
        n = 40
        pairs = {(i, j): (img(i, i), img(i, j)) for i in range(n) for j in range(n) if i != j}
        labels = {(i, j): (lab(i, i), lab(i, j)) for i in range(n) for j in range(n) if i != j}
    else:
        if dataset == "ibsr18":  # IBSR_*/ *ana_strip.nii.gz and *seg_ana.nii.gz, subjects in folder order
            dirs = sorted(glob.glob(os.path.join(root, "IBSR18_nitrc", "IBSR_nifti_stripped", "IBSR_*")))
            def one(d, pat):
                g = glob.glob(os.path.join(d, pat))
                return g[0] if len(g) == 1 else sys.exit(f"expected one {pat} in {d}")
            images, labs = [one(d, "*ana_strip.nii.gz") for d in dirs], [one(d, "*seg_ana.nii.gz") for d in dirs]
        else:  # MGH10 / CUMC12: Brains/ (Heads x BrainMasks, made by make_brains.py) and Atlases/, numeric order
            name = dataset.upper()
            images = numbered([f for f in glob.glob(os.path.join(root, name, "Brains", "*"))
                               if re.search(r"\.(nii\.gz|nii|img)$", f)])
            labs = numbered(glob.glob(os.path.join(root, name, "Atlases", "*.img")))
        n = len(images)
        if n == 0 or len(labs) != n:
            sys.exit(f"{dataset}: {n} images, {len(labs)} label maps")
        pairs = {(i, j): (images[i], images[j]) for i in range(n) for j in range(n) if i != j}
        labels = {(i, j): (labs[i], labs[j]) for i in range(n) for j in range(n) if i != j}
    missing = [x for pr in pairs.values() for x in pr if not os.path.exists(x)]
    if missing:
        sys.exit(f"{len(missing)} input files missing, e.g. {missing[0]}")
    return n, pairs, labels


def stage(pair_paths, block):
    """Copy this block's images (plus Analyze .hdr) to FIG4A_STAGE_DIR (node-local) before any timing."""
    d = os.environ.get("FIG4A_STAGE_DIR")
    if not d:
        return pair_paths
    os.makedirs(d, exist_ok=True)
    local = {}
    for pr in block:
        for f in pair_paths[pr]:
            if f not in local:
                local[f] = os.path.join(d, os.path.basename(f))
                shutil.copy2(f, local[f])
                if f.endswith(".img"):
                    shutil.copy2(f[:-4] + ".hdr", local[f][:-4] + ".hdr")
    print(f"staged {len(local)} images to {d}", flush=True)
    return {pr: tuple(local[f] for f in pair_paths[pr]) for pr in block}


def meta(args, config, torch=None):
    def versions():
        out = {"python": platform.python_version()}
        for m in ["torch", "ants", "fireants", "SimpleITK"]:
            try:
                out[m] = getattr(__import__(m), "__version__", "unknown")
            except Exception as e:
                out[m] = f"unavailable: {e}"
        return out
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    here = os.path.dirname(os.path.abspath(sys.argv[0]))
    hc = os.path.join(here, "HARNESS_COMMIT")
    return {"host": socket.gethostname(), "cpu": cpu, "nproc": os.cpu_count(), "threads": args.threads,
            "device": args.device, "gpu": torch.cuda.get_device_name(0) if (torch and args.device == "cuda") else None,
            "versions": versions(), "fireants_commit": os.environ.get("FIREANTS_COMMIT", "3a0a6a9"),
            "harness_commit": open(hc).read().strip() if os.path.exists(hc) else None, "harness": os.path.basename(sys.argv[0]),
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "tag": args.tag, "init": args.init, "config": config}


def todo_pairs(args, pair_paths, n_subjects, config, resume_keys=None):
    """Pairs of the selected block not yet logged with the same input files, init and config (or, with resume_keys,
    the same values of those config keys). Returns (log_path, todo)."""
    block = sorted(pair_paths)[args.pair_start: (None if args.pair_end < 0 else args.pair_end)]
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, f"{args.dataset}__{args.method}__{args.device}{'__' + args.tag if args.tag else ''}.jsonl")
    pick = (lambda c: {k: (c or {}).get(k) for k in resume_keys}) if resume_keys else (lambda c: c)
    done = set()
    if os.path.exists(log_path):
        for line in open(log_path):
            r = json.loads(line)
            k = (r.get("fixed_idx"), r.get("moving_idx"))
            if not r.get("warmup") and k in pair_paths and r.get("init") == args.init and pick(r.get("config")) == pick(config) \
                    and (r.get("fixed"), r.get("moving")) == tuple(os.path.basename(x) for x in pair_paths[k]):
                done.add(k)
    todo = [pr for pr in block if pr not in done]
    print(f"{args.dataset}/{args.method}/{args.device}: {n_subjects} subjects, {len(block)} pairs, {len(block) - len(todo)} done, "
          f"{len(todo)} to run", flush=True)
    return log_path, todo


def write(log_path, rec):
    with open(log_path, "a") as fh:
        fh.write(json.dumps(rec) + "\n"); fh.flush(); os.fsync(fh.fileno())


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def timing_loop(args, log_path, todo, pair_paths, one, meta_rec, warmup=False):
    if todo and warmup:  # untimed warm-up (CUDA context, kernels), logged and flagged
        write(log_path, {"warmup": True, "fixed_idx": todo[0][0], "moving_idx": todo[0][1], "seconds": one(todo[0])[0],
                         "time_utc": now(), **meta_rec})
    for n, pr in enumerate(todo):
        seconds, extra = one(pr)
        fixed, moving = (os.path.basename(x) for x in pair_paths[pr])
        write(log_path, {"dataset": args.dataset, "method": args.method, "fixed_idx": pr[0], "moving_idx": pr[1],
                         "fixed": fixed, "moving": moving, "seconds": seconds, "time_utc": now(), **(extra or {}), **meta_rec})
        print(f"[{n+1}/{len(todo)}] {fixed} <- {moving}: {seconds:.2f}s"
              + (f"  Dice {extra['dice']['mean_overlap']:.4f}" if extra and "dice" in extra else ""), flush=True)


def tmpdir():
    return tempfile.mkdtemp(prefix="fig4a_", dir=os.environ.get("FIG4A_TMP", tempfile.gettempdir()))
