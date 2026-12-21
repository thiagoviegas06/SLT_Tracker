"""NN4 training on the frozen-KS AL032 population (PLAN §12).

    python code/train_nn4_al032.py --arm smoke --teach none --limit 20000 --cycles 1 \\
        --nn-steps 20 --update-batches 4 --accept-batches 4 --batch 64

    # NEXT_MODEL_ACTION.md reference: time split, searched (q, tau), shared tau, min_sep 4
    python code/train_nn4_al032.py --arm s1_search_s1 --teach none \\
        --split-dir runs/splits/AL032_2019-11-21_time_801010_gap10 \\
        --init runs/<fresh session-1 codebook>/temporal_init.pt \\
        --dict-tag lrn512_ksfrozen_al032_12sess_shankall_good_exp_M8_kmeans_mpfix \\
        --q-mode search --lag-per-atom 0 --tau-max 45 --min-sep 4 --seed 1

Fits am15577's NN4 network to OUR 3,367-unit / 49.4 M-spike pooled population, using OUR
M=16 temporal codebook (§10.6) and an AL032 spatial dictionary. This is a RE-FIT, not the v3
transfer arm: nothing is loaded from a trained checkpoint, so §6's NP1.0->NP2.0 question and
§10.3's 64-vs-16 shape block both fall away.

WHAT IS HIS AND WHAT IS OURS
----------------------------
His, imported live and unmodified from `SLT_ICLR_am15577/NN/v4`:

    v4_model.V4Net / V4Config      the network and the SLT decoder
    codebook.{loo_gain, trusted_mask, accumulate, propose_omega, refit_phi, interp_state}
                                   the ENTIRE slow loop -- spec 13-22
    diagnostics.codebook_report    the per-update diagnostics

Ours: the data path (his `SpikeSet` walks one results tree; we walk 12 pooled memmaps), the
AL032 probe tensors (`sltnn_np2_adapter`), and the orchestration below. `v4_train.py` itself
is NOT importable -- its preamble loads HIS `spiketensor` fork to get a dictionary, and the
two forks cannot coexist in one interpreter (§4). Everything it needs from that fork, our
adapter already produces from ours, so only the ~40-line lifecycle is re-expressed here.
All four of his modules are pure numpy/torch + `sltnn.{amplitude,decoder}` and import no
`spiketensor`, which is what makes this safe -- verified, not assumed.

⚠️ HIS v4 IS UNDER ACTIVE DEVELOPMENT. Every checkpoint stamps the sha256 of his source files.
Runs whose hashes differ are not comparable. Since 2026-09-27 the DEFAULT source is the pinned
copy `vendor/nn4_v4_43c256bc4b42/` (see its MANIFEST.txt), not his live tree; `--his-src`
selects another. The deployed `nn4_al032_frozen` checkpoint was trained on his live tree at
v4_model.py sha256 ba3eb8..., whose V4Config defaulted to lag_per_atom=True; the pinned copy
defaults to False. So the selector settings are now EXPLICIT flags (--q-mode, --lag-per-atom,
--tau-max, --tau-grid-step, --min-sep) and are written into provenance and every checkpoint.

TIME SPLIT (NEXT_MODEL_ACTION.md). `--split-dir` points at a manifest from
make_time_split_al032.py. Training rows and the codebook accept pool are drawn from its
`train` block only; a fixed sample of its `val` block is scored every cycle (`ve_val`), and
`best.pt` is the cycle with the highest `ve_val`. The `test` block is never read here.

⚠️ THE SPATIAL DICTIONARY IS THE OUTPUT RESOLUTION. `pos = cpos[idn]` is a 512-way one-hot,
so the network can never emit a position the dictionary does not contain (§12.1). Training
against a degenerate dictionary produces a degenerate localizer, and the run log prints the
distinct-site count for exactly that reason. See §11 before choosing `--dict-tag`.

⚠️ TWO LOOPS, NEVER AT ONCE (spec 23). During the fast phase the dictionary, Omega and phi
are frozen buffers and only theta_NN moves; during the slow phase theta_NN is frozen and only
the temporal state moves. `--teach none` freezes the codebook for the whole run -- that is
the arm that uses our extracted codebook EXACTLY as extracted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import sltnn_np2_adapter as AD                                        # noqa: E402

V4 = AD.SLT_ICLR / "NN" / "v4"                  # his LIVE tree (drifts)
VENDOR = HERE.parent / "vendor" / "nn4_v4_43c256bc4b42"   # pinned copy, the default
HIS_FILES = ("v4_model.py", "codebook.py", "diagnostics.py", "slt_temporal.py",
             "sltnn/amplitude.py", "sltnn/decoder.py")


def _sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_his_nn4(src: Path = VENDOR):
    """Import his NN4 machinery read-only from `src`. Returns (V4Config, V4Net, CB, report,
    hashes). Asserts every module, `sltnn` included, really came from `src` -- a stale entry
    earlier on sys.path would otherwise silently shadow the pinned copy."""
    src = Path(src).resolve()
    if not (src / "v4_model.py").is_file():
        raise SystemExit(f"his v4 source not found: {src}")
    sys.path.insert(0, str(src))
    import v4_model, codebook as CB, diagnostics                      # noqa: E402,E401
    from sltnn import amplitude, decoder                              # noqa: E402
    for mod in (v4_model, CB, diagnostics, amplitude, decoder):
        if src not in Path(mod.__file__).resolve().parents:
            raise SystemExit(f"{mod.__name__} imported from {mod.__file__}, not from {src}")
    return (v4_model.V4Config, v4_model.V4Net, CB, diagnostics.codebook_report,
            {f: _sha256(src / f) for f in HIS_FILES})


class PooledBatches:
    """Minibatches of pooled rows, read straight off the 12 staged memmaps.

    Re-iterable, because the slow loop walks the pool more than once and the accept/reject
    test is only meaningful if `eval_pool` sees the SAME spikes before and after a proposal.
    `shuffle=True` reshuffles per epoch for the fast loop; the pool loader must not.
    """

    def __init__(self, rec, rows: np.ndarray, batch: int, device: str,
                 shuffle: bool = False, seed: int = 0):
        self.rec, self.rows, self.batch = rec, np.asarray(rows), int(batch)
        self.device, self.shuffle = device, shuffle
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return (len(self.rows) + self.batch - 1) // self.batch

    def __iter__(self):
        rows = self.rows
        if self.shuffle:
            rows = rows[self.rng.permutation(len(rows))]
        for i in range(0, len(rows), self.batch):
            sel = np.sort(rows[i:i + self.batch])       # sorted: memmap locality
            Y = AD.waveform_batch(self.rec, sel, self.device)
            ch = torch.as_tensor(self.rec.spike_channels[sel].astype(np.int64),
                                 device=self.device)
            yield Y, ch


class RamBatches:
    """Minibatches served from an in-RAM cache -- same interface as `PooledBatches`.

    ⚠️ WHY THIS EXISTS. His `SpikeSet` walks ONE session; we walk 12 memmaps totalling
    ~248 GB, and the measured random-read rate is ~400 spikes/s (the §10 extractor read
    200 k rows in ~8 min). A 12-cycle run draws 4000 x 256 x 12 = 12.3 M spikes, which
    streamed would be ~8 h of pure I/O with the GPU idle. Caching a subsample once turns
    that into one sequential fill.

    Training on a subsample is not a compromise of the frozen-population constraint (§8):
    theta_NN is fitted on a sample, and the RELOCALIZATION pass afterwards must still cover
    all 49.4 M pooled rows. Those are different passes.
    """

    def __init__(self, Y: torch.Tensor, ch: torch.Tensor, idx: np.ndarray, batch: int,
                 device: str, shuffle: bool = False, seed: int = 0):
        self.Y, self.ch, self.idx = Y, ch, np.asarray(idx)
        self.batch, self.device, self.shuffle = int(batch), device, shuffle
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return (len(self.idx) + self.batch - 1) // self.batch

    def __iter__(self):
        idx = self.idx
        if self.shuffle:
            idx = idx[self.rng.permutation(len(idx))]
        for i in range(0, len(idx), self.batch):
            sel = torch.as_tensor(idx[i:i + self.batch], dtype=torch.long)
            yield self.Y[sel].to(self.device), self.ch[sel].to(self.device)


def materialize(rec, rows: np.ndarray, chunk: int = 8192, verbose: bool = True):
    """Read `rows` off the memmaps once into RAM. ~3.6 kB/spike, so 2 M rows ~ 7.2 GB."""
    rows = np.sort(np.asarray(rows))
    Y = torch.empty((len(rows), 10, 90), dtype=torch.float32)
    t0 = time.perf_counter()
    for i in range(0, len(rows), chunk):
        sel = rows[i:i + chunk]
        Y[i:i + len(sel)] = AD.waveform_batch(rec, sel, "cpu")
        if verbose and (i // chunk) % 20 == 0:
            print(f"  cached {min(i + len(sel), len(rows)):,}/{len(rows):,}"
                  f"  ({time.perf_counter() - t0:.0f}s)", flush=True)
    ch = torch.as_tensor(rec.spike_channels[rows].astype(np.int64))
    print(f"  cached {len(rows):,} spikes in {time.perf_counter() - t0:.0f}s "
          f"({Y.numel() * 4 / 1e9:.1f} GB)", flush=True)
    return Y, ch, rows


def fwd(model, Y, ch, geom_all):
    """⚠️ The model's second argument is the PEAK CHANNEL id (0..383), which indexes the
    frozen footprint table -- not a spike index. His `v4_train.fwd` carries the same warning
    because passing a spike id here indexes a 384-row table with a 49-million-row value."""
    return model(Y, ch, geom_all[ch])


@torch.no_grad()
def eval_pool(model, batches, geom_all, max_batches: int = 0) -> float:
    """VE over a FIXED pool with whatever codebook is currently installed -- the accept /
    reject objective for a temporal proposal (spec 22)."""
    sse = tot = 0.0
    for i, (Y, ch) in enumerate(batches):
        o = fwd(model, Y, ch, geom_all)
        sse += float(((Y - o["Yhat"]) ** 2).sum())
        tot += float((Y ** 2).sum())
        if max_batches and i + 1 >= max_batches:
            break
    return 1.0 - sse / max(tot, 1e-12)


def slow_update(model, pool, geom_all, CB, codebook_report, a, dev):
    """One codebook update: accumulate -> propose -> joint backtrack -> accept or roll back.

    The arithmetic is entirely his (`codebook.py`); this function only sequences it, and is
    a re-expression of `v4_train.slow_update` against our data path.
    """
    M = int(model.omega.shape[0])
    cos_max = float(np.cos(np.radians(a.cone_deg)))
    om_old, phi_old = model.omega.clone(), model.phi.clone()
    C = W = counts = None
    usage = torch.zeros(M, dtype=torch.float64, device=dev)

    model.eval()
    with torch.no_grad():
        for i, (Y, ch) in enumerate(pool):
            o = fwd(model, Y, ch, geom_all)
            gains = CB.loo_gain(o, sweeps=a.loo_sweeps)
            tr = CB.trusted_mask(gains, o["amp"], a.teach, a.gamma)
            C, W, counts = CB.accumulate(Y, o, tr, M, C, W, counts)
            usage.index_add_(0, o["atom"].reshape(-1).long(),
                             o["amp"].reshape(-1).double().clamp_min(0))
            if a.update_batches and i + 1 >= a.update_batches:
                break

        om_prop = CB.propose_omega(C, counts, om_old, phi_old, model.assign, cos_max)
        phi_prop = CB.refit_phi(om_prop, W, model.assign, phi_old)

        before = eval_pool(model, pool, geom_all, a.accept_batches)
        accepted, chosen, ve = False, 0.0, before
        for alpha in (1.0, 0.5, 0.25):
            om_a, phi_a = CB.interp_state(om_old, om_prop, phi_old, phi_prop,
                                          model.assign, cos_max, alpha)
            model.set_codebook(om_a, phi_a)
            ve = eval_pool(model, pool, geom_all, a.accept_batches)
            if ve >= before:                     # spec 22: accept iff it does not worsen
                accepted, chosen = True, alpha
                break
        if not accepted:                         # spec 22: else restore the incumbent
            model.set_codebook(om_old, phi_old)
            ve = before

    rep = codebook_report(model.omega, model.phi, om_old, phi_old, counts, usage,
                          cos_max, model.assign)
    rep.update(ve_before=before, ve_after=ve, accepted=accepted, alpha=chosen,
               teach=a.teach, gamma=a.gamma if a.teach == "vr" else None)
    return accepted, chosen, rep


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, help="run name, e.g. nn4_al032_B")
    ap.add_argument("--teach", default="none",
                    choices=("all", "dominant", "vr", "none"),
                    help="which sources may teach Omega (spec 28). DEFAULT `none` = keep "
                         "our extracted codebook exactly as extracted (§12.2)")
    ap.add_argument("--gamma", type=float, default=0.2, help="v_r threshold, arm C only")
    ap.add_argument("--init", default=str(HERE.parent / "runs"
                                          / "codebook_bandpass_cmr_M16_c35"
                                          / "temporal_init.pt"),
                    help="our temporal codebook (§10.6)")
    ap.add_argument("--mode", default="bandpass_cmr", choices=["bandpass_cmr", "raw"])
    ap.add_argument("--animal", default="AL032", choices=["AL032", "AL031"],
                    help="which animal's frozen population to load (default AL032; added 2026-09-30)")
    ap.add_argument("--dict-tag", default=AD.DICT_TAG,
                    help="spatial dictionary. ⚠️ THIS IS THE OUTPUT RESOLUTION (§12.1)")
    ap.add_argument("--cycles", type=int, default=12)
    ap.add_argument("--nn-steps", type=int, default=4000)
    ap.add_argument("--update-batches", type=int, default=200)
    ap.add_argument("--accept-batches", type=int, default=60)
    ap.add_argument("--pool-spikes", type=int, default=200_000,
                    help="fixed, seeded pool for the slow loop and the accept test")
    ap.add_argument("--loo-sweeps", type=int, default=60)
    ap.add_argument("--cone-deg", type=float, default=35.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="cap pooled rows (smoke runs only)")
    ap.add_argument("--cache-spikes", type=int, default=2_000_000,
                    help="materialize this many pooled rows into RAM before training "
                         "(0 = stream from the memmaps; see RamBatches for why not)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--his-src", default=str(VENDOR),
                    help="his NN4 source dir (default: the pinned vendor copy)")
    # ⚠️ selector settings: explicit, because the pinned V4Config defaults differ from the
    # ones the deployed checkpoint was trained under (lag_per_atom True -> False).
    ap.add_argument("--q-mode", default="learned", choices=("learned", "analytic", "search"))
    ap.add_argument("--lag-per-atom", type=int, choices=(0, 1), default=1,
                    help="1 = one tau per candidate atom (the deployed setting)")
    ap.add_argument("--tau-max", type=float, default=45.0)
    ap.add_argument("--tau-grid-step", type=float, default=1.0, help="q_mode=search only")
    ap.add_argument("--min-sep", type=float, default=0.0)
    ap.add_argument("--split-dir", default=None,
                    help="make_time_split_al032.py manifest: train rows from `train`, "
                         "per-cycle ve_val on `val`; `test` is never read")
    ap.add_argument("--val-spikes", type=int, default=50_000,
                    help="fixed val sample, drawn with --val-seed so every arm and seed "
                         "scores the SAME spikes")
    ap.add_argument("--val-seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true",
                    help="continue from <out>/ckpt.pt; refuses if the settings differ")
    a = ap.parse_args()

    dev = a.device
    out = Path(a.out) if a.out else HERE.parent / "runs" / a.arm
    out.mkdir(parents=True, exist_ok=True)

    V4Config, V4Net, CB, codebook_report, hashes = load_his_nn4(Path(a.his_src))
    print(f"{a.arm}: teach={a.teach} cycles={a.cycles} nn_steps={a.nn_steps} dev={dev}",
          flush=True)
    print(f"his NN4 from {a.his_src}, sha256:", flush=True)
    for f, h in hashes.items():
        print(f"  {f:<18} {h[:16]}", flush=True)

    sys.path.insert(0, str(AD.KS_CODE))
    from ksfrozen_pooled_data import load_ksfrozen_pooled                  # noqa: E402
    rec = load_ksfrozen_pooled(mode=a.mode, good_units_only=True, animal=a.animal)
    print(f"\npooled: {rec.name}\n  {rec.n_spikes:,} spikes, mode={a.mode}", flush=True)

    # §5: the channel lookup is PERSISTED and verified, never recomputed and trusted.
    lookup = AD.resolve_channel_lookup(rec)
    dic = AD.build_np2_dictionary(rec, a.dict_tag)

    cpos = np.asarray(dic.candidate_pos)
    n_distinct = len(np.unique(np.round(cpos, 3), axis=0))
    print(f"\ndictionary {a.dict_tag}: {len(cpos)} atoms, {n_distinct} DISTINCT positions",
          flush=True)
    if n_distinct < len(cpos):
        print(f"  ⚠️  the network can only ever emit {n_distinct} distinct offsets -- "
              f"`pos = cpos[idn]` is a one-hot selection (§12.1). See PLAN §11.", flush=True)

    init = torch.load(a.init, map_location="cpu", weights_only=False)
    cfg = V4Config(M=len(init["omega"]), q_mode=a.q_mode, lag_per_atom=bool(a.lag_per_atom),
                   tau_max=a.tau_max, tau_grid_step=a.tau_grid_step, min_sep=a.min_sep)
    print(f"selector: q_mode={cfg.q_mode} lag_per_atom={cfg.lag_per_atom} "
          f"tau_max={cfg.tau_max} grid={cfg.tau_grid_step} min_sep={cfg.min_sep} "
          f"spatial={cfg.spatial_mode} R={cfg.R}", flush=True)
    print(f"codebook {Path(a.init).parent.name}: M={cfg.M}, t_ref={int(init['t_ref'])}",
          flush=True)

    geom_all = torch.as_tensor(
        AD.encoder_geometry(rec.channel_locations, lookup, cfg.geom_mode), device=dev)
    AD.geometry_report(rec.channel_locations, lookup, cfg.geom_scale)

    model = V4Net(cfg, np.asarray(dic.footprints), cpos,
                  np.asarray(dic.cfg_id_by_channel),
                  init["omega"], init["phi"], init["assign"]).to(dev)

    rng = np.random.default_rng(a.seed)
    n = int(rec.n_spikes)
    split, val_rows = None, None
    if a.split_dir:
        from make_time_split_al032 import load_split                      # noqa: E402
        split = load_split(a.split_dir, verify_n_pooled=n)
        cand = split["train"]
        m = len(cand)
        take = min(x for x in (m, a.limit or m, a.cache_spikes or m))
        all_rows = cand if take >= m else np.sort(rng.choice(cand, size=take, replace=False))
        vc = split["val"]
        vrng = np.random.default_rng(a.val_seed)
        val_rows = (vc if a.val_spikes <= 0 or a.val_spikes >= len(vc) else
                    np.sort(vrng.choice(vc, size=a.val_spikes, replace=False)))
        print(f"\nsplit {split['manifest'].get('session') or '+'.join(split['manifest'].get('sessions', []))} fp "
              f"{split['manifest']['fingerprint'][:16]}: train block {m:,}, val block "
              f"{len(vc):,} (scoring {len(val_rows):,}); test block NOT read", flush=True)
    else:
        take = min(x for x in (n, a.limit or n, a.cache_spikes or n))
        all_rows = (np.arange(n) if take >= n else
                    np.sort(rng.choice(n, size=take, replace=False)))
    pool_rows = np.sort(rng.choice(all_rows, size=min(a.pool_spikes, len(all_rows)),
                                   replace=False))
    print(f"\ntrain rows {len(all_rows):,} of {n:,} pooled · "
          f"fixed pool {len(pool_rows):,}", flush=True)

    if a.cache_spikes:
        Yc, chc, all_rows = materialize(rec, all_rows)
        where = {int(r): i for i, r in enumerate(all_rows)}
        pool_idx = np.array([where[int(r)] for r in pool_rows], np.int64)
        train = RamBatches(Yc, chc, np.arange(len(all_rows)), a.batch, dev,
                           shuffle=True, seed=a.seed)
        pool = RamBatches(Yc, chc, pool_idx, a.batch, dev, shuffle=False)
    else:
        train = PooledBatches(rec, all_rows, a.batch, dev, shuffle=True, seed=a.seed)
        pool = PooledBatches(rec, pool_rows, a.batch, dev, shuffle=False)
    valb = None
    if val_rows is not None:
        Yv, chv, val_rows = materialize(rec, val_rows)
        valb = RamBatches(Yv, chv, np.arange(len(val_rows)), a.batch, dev, shuffle=False)

    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    prov = {
        "arm": a.arm, "teach": a.teach, "gamma": a.gamma, "mode": a.mode, "animal": a.animal,
        "dictionary_tag": a.dict_tag, "dictionary_distinct_positions": int(n_distinct),
        "dictionary_fingerprint": str(dic.fingerprint()),
        "codebook_init": str(a.init), "M": int(cfg.M), "t_ref": int(init["t_ref"]),
        "his_sha256": hashes, "n_pooled": n, "n_train_rows": int(len(all_rows)),
        "n_pool_rows": int(len(pool_rows)), "seed": a.seed,
        "cache_spikes": int(a.cache_spikes),
        "numpy_version": np.__version__, "torch_version": torch.__version__,
        "channel_lookup_sha256": hashlib.sha256(
            np.ascontiguousarray(lookup).tobytes()).hexdigest(),
        "python": sys.executable,
        "his_src": str(Path(a.his_src).resolve()), "cfg": dict(cfg.__dict__),
        "split_dir": (str(Path(a.split_dir).resolve()) if a.split_dir else None),
        "split_fingerprint": (split["manifest"]["fingerprint"] if split else None),
        "n_val_rows": (int(len(val_rows)) if val_rows is not None else 0),
        "val_seed": a.val_seed,
        "val_rows_sha256": (hashlib.sha256(np.ascontiguousarray(val_rows).tobytes())
                            .hexdigest() if val_rows is not None else None),
    }
    history, step, start, best_val = [], 0, 1, -np.inf
    if a.resume and (out / "ckpt.pt").is_file():
        ck = torch.load(out / "ckpt.pt", map_location="cpu", weights_only=False)
        old = ck["provenance"]
        keys = ("teach", "gamma", "mode", "dictionary_fingerprint", "codebook_init",
                "his_sha256", "seed", "cfg", "split_fingerprint", "val_rows_sha256",
                "n_train_rows", "n_pool_rows", "channel_lookup_sha256")
        diff = [k for k in keys if json.dumps(old.get(k), sort_keys=True, default=str)
                != json.dumps(prov.get(k), sort_keys=True, default=str)]
        if diff:
            raise SystemExit(f"--resume: settings differ from {out / 'ckpt.pt'} in {diff}")
        model.load_state_dict(ck["model"])
        model.set_codebook(ck["omega"], ck["phi"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        history = json.loads((out / "history.json").read_text())[:int(ck["cycle"])]
        step, start = int(ck["step"]), int(ck["cycle"]) + 1
        best_val = max((h.get("ve_val", -np.inf) for h in history), default=-np.inf)
        print(f"\nRESUMED from cycle {ck['cycle']} (step {step})", flush=True)
    elif (out / "ckpt.pt").is_file():
        raise SystemExit(f"{out} already holds a checkpoint; pass --resume or a new --out")
    (out / "provenance.json").write_text(json.dumps(prov, indent=1, default=str))

    for cyc in range(start, a.cycles + 1):
        model.train()
        if split is not None:
            # per-cycle shuffle seed, so a resumed run sees the same batches as an
            # uninterrupted one (old runs without --split-dir keep their original stream)
            train.rng = np.random.default_rng([a.seed, cyc])
        t0, run, it = time.perf_counter(), [], iter(train)
        for _ in range(a.nn_steps):
            try:
                Y, ch = next(it)
            except StopIteration:
                it = iter(train); Y, ch = next(it)
            o = fwd(model, Y, ch, geom_all)
            loss = ((Y - o["Yhat"]) ** 2).sum() / (Y ** 2).sum().clamp_min(1e-12)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            run.append(float(loss.detach())); step += 1

        if a.teach == "none":
            ve = eval_pool(model, pool, geom_all, a.accept_batches)
            rep = codebook_report(model.omega, model.phi, model.omega, model.phi,
                                  None, None, float(np.cos(np.radians(a.cone_deg))),
                                  model.assign)
            rep.update(ve_before=ve, ve_after=ve, accepted=False, alpha=0.0,
                       teach="none", gamma=None)
            accepted, alpha = False, 0.0
        else:
            accepted, alpha, rep = slow_update(model, pool, geom_all, CB,
                                               codebook_report, a, dev)
        rep.update(cycle=cyc, step=step, train_loss=float(np.mean(run[-200:])),
                   wall_s=time.perf_counter() - t0)
        if valb is not None:
            model.eval()
            rep["ve_val"] = eval_pool(model, valb, geom_all, 0)
        history.append(rep)
        print(f"  cycle {cyc}/{a.cycles}: VE {rep['ve_before']:.4f} -> "
              f"{rep['ve_after']:.4f} "
              f"[{'accepted a=' + str(alpha) if accepted else ('frozen' if a.teach == 'none' else 'ROLLED BACK')}]"
              f" · train_loss {rep['train_loss']:.4f}"
              f" · eff_rank {rep['eff_rank']:.2f} · compound {rep['n_compound']}"
              f" · near-dup {rep['n_near_duplicate_pairs']}"
              f" · {rep['wall_s']:.0f}s"
              + (f" · ve_val {rep['ve_val']:.4f}" if "ve_val" in rep else ""), flush=True)
        (out / "history.json").write_text(json.dumps(history, indent=1, default=str))
        state = {"model": model.state_dict(), "cfg": dict(cfg.__dict__),
                 "omega": model.omega.cpu(), "phi": model.phi.cpu(),
                 "assign": model.assign.cpu(), "t_ref": int(init["t_ref"]),
                 "cone_deg": a.cone_deg, "dictionary_tag": a.dict_tag,
                 "teach": a.teach, "gamma": a.gamma, "cycle": cyc, "step": step,
                 "provenance": prov, "opt": opt.state_dict(),
                 "ve_val": rep.get("ve_val")}
        if valb is not None:
            torch.save(state, out / f"ck_cycle{cyc:02d}.pt")
            if rep["ve_val"] > best_val:
                best_val = rep["ve_val"]
                torch.save(state, out / "best.pt")
        torch.save(state, out / "ckpt.pt")          # written last: the resume point
    print(f"\ndone -> {out}", flush=True)


if __name__ == "__main__":
    main()
