"""ANTs (ANTsPy) CPU timing for Fig. 4a. FireANTs is timed by bench.py; shared code is in fig4a_common.py.

Schedule: SyNOnly, CC metric with radius 3 (7^3 window), iterations 200/100/50 at
shrink 4/2/1.
Untimed centre-of-mass translation as the initial transform (--init com, default), as for FireANTs.
Only the ants.registration call is timed.
"""
import os, shutil, sys, time
import fig4a_common as C

p = C.parser(["ants"], "ANTs timing")
args = p.parse_args()
if args.device != "cpu":
    sys.exit("ANTs is CPU-only")
C.set_threads(args.threads)
import numpy as np
import ants

CONFIG = {"schedule": "SyNOnly, CC radius 3, iterations 200/100/50 at shrink 4/2/1",
          "type_of_transform": "SyNOnly", "syn_metric": "CC", "cc_radius": 3, "reg_iterations": [200, 100, 50]}
N, PAIRS, _ = C.pairs_for(args.dataset, args.data_root)
log_path, todo = C.todo_pairs(args, PAIRS, N, CONFIG,
                              resume_keys=["type_of_transform", "syn_metric", "cc_radius", "reg_iterations"])
PAIRS = C.stage(PAIRS, todo)


def register(pair):
    tmp = C.tmpdir()
    try:
        f, m = ants.image_read(PAIRS[pair][0]), ants.image_read(PAIRS[pair][1])
        init = "Identity"
        if args.init == "com":  # translation taking the fixed image's centre of mass to the moving image's
            shift = np.array(ants.get_center_of_mass(m)) - np.array(ants.get_center_of_mass(f))
            tx = ants.create_ants_transform(transform_type="AffineTransform", dimension=3,
                                            translation=tuple(float(x) for x in shift))
            init = [os.path.join(tmp, "com_init.mat")]
            ants.write_transform(tx, init[0])
        t = time.perf_counter()
        ants.registration(fixed=f, moving=m, type_of_transform="SyNOnly", initial_transform=init, syn_metric="CC",
                          syn_sampling=CONFIG["cc_radius"], reg_iterations=tuple(CONFIG["reg_iterations"]),
                          outprefix=os.path.join(tmp, "ants_"))
        return time.perf_counter() - t, None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


C.timing_loop(args, log_path, todo, PAIRS, register, C.meta(args, CONFIG))
