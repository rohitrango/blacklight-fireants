"""FireANTs timing and Dice for Fig. 4a, following the four test scripts (fireants/scripts/pairwise/test_*.py @ 3a0a6a9).
ANTs is timed by ants_bench.py; shared code is in fig4a_common.py.

One process = one (dataset, method, device), optionally a block of the sorted pair list. Each pair writes one JSON
line immediately (raw seconds); re-running resumes. Only the deformable registration call is timed
(time.perf_counter, CUDA synchronised on GPU); loading, initialisation, affine and Dice are not.

Per dataset, FireANTs uses its script's settings exactly (FIREANTS below). Deliberate deviations from the scripts:
- every ordered pair is timed (the scripts stop after 10 pairs on CPU);
- untimed centre-of-mass initialisation first (--init com, default; the scripts start from identity, which fails
  on IBSR18 subjects whose headers place the brain ~13 mm away);
- GPU loss is fusedcc for every dataset (test_ibsr.py passes no loss_type, i.e. plain cc);
- LPBA40 registers the intensity images (test_lpba40.py @ 3a0a6a9 points DATA_DIR at the label folder);
- GPU: one untimed warm-up registration per process, logged with "warmup": true.
"""
import os, re, sys, time
import fig4a_common as C

p = C.parser(["fireants_greedy", "fireants_syn"], "FireANTs timing / Dice (per-dataset script settings)")
p.add_argument("--dice", action="store_true",
               help="after the timed call, warp the moving labels and record the scripts' metrics "
                    "(evaluate >= 0.5, compute_metrics); untimed")
args = p.parse_args()
C.set_threads(args.threads)
import numpy as np
import torch
torch.set_num_threads(args.threads)

# copied from fireants/scripts/pairwise/test_*.py @ 3a0a6a9 (scales 4/2/1, compositive, Adam in every script)
FIREANTS = {
    "mgh10": {"affine_iters": [100, 50, 25, 20],
              "fireants_greedy": dict(iterations=[200, 100, 50], cc_kernel_size=7, smooth_grad_sigma=0.25, optimizer_lr=0.5),
              "fireants_syn": dict(iterations=[200, 100, 25], cc_kernel_size=7, optimizer_lr=0.25,
                                   smooth_grad_sigma=0.25, smooth_warp_sigma=0.5)},
    "cumc12": {"affine_iters": [100, 50, 25, 20],
               "fireants_greedy": dict(iterations=[200, 100, 25], cc_kernel_size=5, smooth_grad_sigma=1, optimizer_lr=0.5),
               "fireants_syn": dict(iterations=[100, 50, 25], cc_kernel_size=5, optimizer_lr=0.5, smooth_grad_sigma=1)},
    "ibsr18": {"affine_iters": [200, 100, 50, 20],
               "fireants_greedy": dict(iterations=[200, 100, 25], cc_kernel_size=5, smooth_grad_sigma=1, optimizer_lr=0.5),
               "fireants_syn": dict(iterations=[100, 50, 50], cc_kernel_size=5, optimizer_lr=0.5, smooth_grad_sigma=1,
                                    smooth_warp_sigma=0.5, optimizer_params={"beta1": 0.5, "beta2": 0.75})},
    "lpba40": {"affine_iters": [100, 50, 25, 20],
               "fireants_greedy": dict(iterations=[200, 100, 50], cc_kernel_size=7, smooth_grad_sigma=2,
                                       smooth_warp_sigma=0.5, optimizer_lr=0.5),
               "fireants_syn": dict(iterations=[100, 75, 50], cc_kernel_size=5, optimizer_lr=0.5, smooth_grad_sigma=1)},
}
S = FIREANTS[args.dataset]
LOSS = "fusedcc" if args.device == "cuda" else "cc"
CONFIG = {"settings_from": C.SCRIPT[args.dataset], "affine_iters": S["affine_iters"], "loss": LOSS, **S[args.method]}

N, PAIRS, LABELS = C.pairs_for(args.dataset, args.data_root)
LABELS_ALL = None
if args.dice:  # the script's label list (first entry 0 = background, dropped by FireANTs' one-hot)
    import fireants
    src = open(os.path.join(os.path.dirname(fireants.__file__), "scripts", "pairwise", C.SCRIPT[args.dataset])).read()
    LABELS_ALL = eval(re.search(r"labels_all = np\.array\((\[.*?\])\)", src, re.S).group(1))
log_path, todo = C.todo_pairs(args, PAIRS, N, CONFIG)
PAIRS = C.stage(PAIRS, todo)


def sync():
    if args.device == "cuda":
        torch.cuda.synchronize()


def register(pair):
    from fireants.io.image import Image, BatchedImages
    from fireants.registration.affine import AffineRegistration
    from fireants.registration.greedy import GreedyRegistration
    from fireants.registration.syn import SyNRegistration
    dev = args.device
    fixed = BatchedImages(Image.load_file(PAIRS[pair][0], device=dev))
    moving = BatchedImages(Image.load_file(PAIRS[pair][1], device=dev))
    init = None
    if args.init == "com":
        from fireants.registration.moments import MomentsRegistration
        mom = MomentsRegistration(1, fixed, moving, moments=1, blur=True, loss_type=LOSS, cc_kernel_size=5)
        mom.optimize()
        init = mom.get_affine_init().detach()
    if dev == "cuda":  # as the scripts: affine pre-registration on GPU only
        aff = AffineRegistration([8, 4, 2, 1], S["affine_iters"], fixed, moving, loss_type=LOSS, optimizer="Adam",
                                 optimizer_lr=3e-4, optimizer_params={}, cc_kernel_size=5, init_rigid=init)
        aff.optimize()
        init = aff.get_affine_matrix().detach()
    Reg = GreedyRegistration if args.method == "fireants_greedy" else SyNRegistration
    reg = Reg(scales=[4, 2, 1], fixed_images=fixed, moving_images=moving, loss_type=LOSS, deformation_type="compositive",
              optimizer="adam", init_affine=init, **S[args.method])
    sync(); t = time.perf_counter()
    reg.optimize()
    sync(); seconds = time.perf_counter() - t
    return seconds, ({"dice": overlap(reg, fixed, moving, *LABELS[pair])} if args.dice else None)


def overlap(reg, fixed, moving, fixed_lab, moving_lab):
    """The scripts' reg.evaluate(fixed_seg, moving_seg) >= 0.5 followed by compute_metrics, computed 8 label channels
    at a time (one warp) so that SyN, which inverts its warp in evaluate, fits in GPU memory. Identical results."""
    import SimpleITK as sitk
    from fireants.interpolator import fireants_interpolator
    dev = args.device

    def labels(path):  # Image.load_file(is_segmentation=True) + the scripts' seg_preprocessor
        raw = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(path)).astype(int)).to(dev).long()
        out = torch.zeros_like(raw)
        for k, v in enumerate(LABELS_ALL):
            out[raw == v] = k
        return out
    fa, ma = labels(fixed_lab), labels(moving_lab)
    if fa.shape != fixed().shape[2:] or ma.shape != moving().shape[2:]:
        sys.exit("label grid differs from image grid")
    with torch.no_grad():
        coords = reg.get_warp_parameters(fixed, moving)
        mode = moving.get_interpolator_type()
        n = int(fa.max())  # integer_to_onehot: channels 1..max label index of the fixed map
        I, Sm, T, SmT, TmS = [], [], [], [], []
        for k0 in range(1, n + 1, 8):
            ks = list(range(k0, min(n, k0 + 7) + 1))
            moved = fireants_interpolator(torch.stack([(ma == k).float() for k in ks])[None], **coords,
                                          mode=mode, align_corners=True)[0] >= 0.5
            for c, k in enumerate(ks):
                s, t = moved[c], fa == k
                I.append(float((s & t).sum())); Sm.append(float(s.sum())); T.append(float(t.sum()))
                SmT.append(float((s & ~t).sum())); TmS.append(float((t & ~s).sum()))
            del moved
    if dev == "cuda":
        torch.cuda.empty_cache()
    with np.errstate(divide="ignore", invalid="ignore"):
        I, Sm, T, SmT, TmS = map(np.array, (I, Sm, T, SmT, TmS))
        return {"labels_from": C.SCRIPT[args.dataset], "n_channels": n,
                "target_overlap": float(np.mean(I / T)), "mean_overlap": float(np.mean(2 * I / (Sm + T))),
                "false_negatives": float(np.mean(TmS / T)), "false_positives": float(np.mean(SmT / Sm)),
                "volume_sim": float(np.mean(2 * np.abs(Sm - T) / (Sm + T))),
                "target_overlap_klein": float(I.sum() / T.sum()), "mean_overlap_klein": float(2 * I.sum() / (Sm.sum() + T.sum())),
                "false_negatives_klein": float(TmS.sum() / T.sum()), "false_positives_klein": float(SmT.sum() / Sm.sum()),
                "volume_sim_klein": float(2 * np.abs(Sm - T).sum() / (Sm.sum() + T.sum()))}


C.timing_loop(args, log_path, todo, PAIRS, register, C.meta(args, CONFIG, torch), warmup=(args.device == "cuda"))
