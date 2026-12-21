"""Run am15577's SLT-NN v3 arms on our frozen-KS AL032 population (NP2.0, 4 shanks).

His v3 network was trained on `np1_raw` -- Steinmetz `dataset1_p1`, a single-shank NP1.0
probe. Nothing in the network is probe-specific EXCEPT three tensors, all of which this
module rebuilds against AL032's geometry:

    footprints          (n_cfg, 10, 512)  the frozen dictionary evaluated per channel config
    cfg_id_by_channel   (384,)            which config each peak channel has
    geom                (384, 10, 2)      the encoder's physical (dx, dy) tokens

Everything else -- the 512 spatial sites, the 64-row temporal codebook Omega, every learned
weight -- is carried over untouched.

WHY THIS DOES NOT NEED HIS FORK ON sys.path
-------------------------------------------
There are two diverged forks of `spiketensor` in this project and they cannot coexist in one
interpreter (same package name, different code):

    ours   code_reconstruction_thiago/repo/spikelocalizationtensor   <- ks_neighborhood.SLT_REPO
    his    SLT_ICLR_am15577/collision/base_implementation

`NN/v3/exp/exp_model.py` needs only `sltnn.decoder` and `sltnn.amplitude`, and BOTH are pure
torch -- no spiketensor import anywhere in them (`sltnn/__init__.py` is empty). So we put his
NN directories on sys.path for the model classes alone and keep OUR fork as the one and only
`spiketensor`. His `exp_train.py` / `export_exp_state.py` do import his fork; we deliberately
do not reuse those entry points for that reason.

TWO PLACES OUR FORK DIFFERS AND THIS MODULE COMPENSATES
------------------------------------------------------
1. `monopole_id` is not in our `fit_lattice.KERNELS`. `ibl_codebook_compat.register()` adds
   it as an alias of `monopole`, which is EXACT for this dictionary (mu_z == 0 for all 512
   sites, falloff carried in `site_sigma`; verified max |ours - theirs| = 0.000e+00 over
   512 sites x 40 contacts). Read that module's docstring before reusing the alias: it is a
   property of THIS dictionary, not of the two kernels. The forbidden combination is their
   codebook against an AL032-fitted dictionary -- not what we do here, since we take their
   dictionary wholesale and only change the geometry it is evaluated on.

2. Our `load_dictionary` lacks his `candidate_pos[:, 2] = site_sigma` fix for `monopole_id`.
   Without it every source would report z = 0, because `mu_site[:, 2]` is identically zero
   and the fitted depth lives in `site_sigma`. `build_np2_dictionary` applies the fix after
   loading rather than patching the shared fork.

CACHING IS OFF, DELIBERATELY. Our fork keys the dictionary cache on `tag` ALONE, so a cached
NP1.0 build of `rawlat512sf0p5_mid_M8` would be served for an NP2.0 request with no error --
his fork fixed exactly this, ours has not. We always rebuild (45 configs, ~0.9 MB, <1 s).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

# This tree consumes the frozen-KS staging pipeline but does not live inside it, so the
# ks_localization code directory goes on sys.path explicitly. Nothing there is modified.
KS_CODE = Path("/scratch/tjv235/lab_research/fall_2026/ICLR_push/kilosort/ks_localization/code")
if str(KS_CODE) not in sys.path:
    sys.path.insert(0, str(KS_CODE))

import ks_neighborhood as KN                                          # noqa: E402

# --------------------------------------------------------------------------- #
# his tree, read-only. We never write into it.
SLT_ICLR = Path("/scratch/tjv235/lab_research/fall_2026/ICLR_push/SLT_ICLR_am15577")
NN_OLD = SLT_ICLR / "NN" / "old"           # sltnn/{decoder,amplitude}.py -- pure torch
NN_V3_EXP = SLT_ICLR / "NN" / "v3" / "exp"  # exp_model.py -- V3Net / V3Config

# Omega and anchor_shift come from the IBL global fit the v3 arms were trained against.
IBL_REF = (SLT_ICLR / "collision" / "base_implementation" / "runs_raw" / "trained_staged")
IBL_RTAG = "uo_monop_M64_R4_s10_P2c35_stg_rawlat512sf0p5"
DICT_TAG = "rawlat512sf0p5_mid_M8"

# our lattice store already holds the copied triplet (SESSION_2026-09-15 sec 5)
DICT_STORE = Path(KN.SLT_REPO) / "zncc" / "runs" / "lattice"


def add_nn_to_path() -> None:
    """Make `exp_model` and `sltnn` importable without importing his spiketensor fork."""
    for p in (NN_V3_EXP, NN_OLD):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


# --------------------------------------------------------------------------- #
def load_omega_and_shift(ref_dir: Path = IBL_REF, rtag: str = IBL_RTAG):
    """(omega (64,90) float32, anchor_shift (384,2) float32) from the reference fit.

    This is the same file `exp_train.py` reads, so the codebook the arms were trained with
    is the codebook they are evaluated with -- byte for byte, not a refit.
    """
    p = Path(ref_dir) / f"multipole_{rtag}.npz"
    if not p.exists():
        raise FileNotFoundError(f"reference fit not found: {p}")
    with np.load(p, allow_pickle=True) as z:
        omega = np.asarray(z["omega"], np.float32)
        ash = np.asarray(z["anchor_shift"], np.float32)
    if omega.shape != (64, 90):
        raise ValueError(f"omega is {omega.shape}, expected (64, 90)")
    return omega, ash


def build_np2_dictionary(rec, dict_tag: str = DICT_TAG, device: str = "cpu",
                         verbose: bool = True):
    """Load `dict_tag` and evaluate its 512 footprints against `rec`'s NP2.0 geometry.

    `rec` is a pooled frozen-KS Recording (`ksfrozen_pooled_data.load_ksfrozen_pooled`).
    Returns our fork's `SpatialDictionary`, with the `monopole_id` depth fix applied.
    """
    import ibl_codebook_compat                               # registers monopole_id
    ibl_codebook_compat.register(verbose=verbose)

    from spiketensor import data as D                        # OUR fork
    from spiketensor.dictionary import load_dictionary

    D.LOADERS["ksfrozen_np2"] = lambda: rec                  # geometry source, nothing else
    dic = load_dictionary(DICT_STORE, dict_tag, "ksfrozen_np2",
                          device=device, cache=None)         # cache=None: see module docstring

    kern = str(dic.metadata.get("kernel", ""))
    if kern == "monopole_id":
        # Our fork reports candidate_pos straight from mu_site, whose z column is
        # identically zero for this dictionary -- the 2-D-localizer failure. The fitted
        # depth is site_sigma. (His dictionary.py does this inside load_dictionary.)
        with np.load(DICT_STORE / f"pi_{dict_tag}.npz") as z:
            sigma = np.asarray(z["site_sigma"], np.float32)
        if len(sigma) != len(dic.candidate_pos):
            raise ValueError(f"site_sigma has {len(sigma)} rows, candidate_pos has "
                             f"{len(dic.candidate_pos)}")
        zcol = np.asarray(dic.candidate_pos[:, 2])
        if np.abs(zcol).max() > 1e-6:
            raise ValueError("candidate_pos[:, 2] is not zero -- the monopole_id depth fix "
                             "would overwrite real values; inspect before proceeding")
        cp = np.array(dic.candidate_pos, np.float32, copy=True)
        cp[:, 2] = sigma
        dic.candidate_pos = cp
        if verbose:
            print(f"compat: monopole_id depth fix applied -- candidate_pos[:, 2] <- "
                  f"site_sigma (range {sigma.min():.2f}..{sigma.max():.2f} um)", flush=True)

    if verbose:
        print(f"dictionary {dic.tag}: {dic.n_candidates} candidates x {dic.n_configs} "
              f"channel configs, kernel {kern}, fingerprint {dic.fingerprint()[:16]}…",
              flush=True)
    return dic


# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
SLOT_STORE = Path(__file__).resolve().parent.parent / "channel_slot_ids.npy"


def slot_store_for(animal: str = "AL032") -> Path:
    """One persisted lookup per probe. AL032 keeps its historical path; any other animal
    keeps it in its own tree, `<ICLR_push>/<animal>_NN/channel_slot_ids_<animal>.npy`
    (added 2026-09-30 for AL031)."""
    if animal == "AL032":
        return SLOT_STORE
    return SLOT_STORE.parent.parent / f"{animal.lower()}_NN" / f"channel_slot_ids_{animal}.npy"


def resolve_channel_lookup(rec, store: "Path | None" = None, verbose: bool = True) -> np.ndarray:
    """Return the 10-slot channel lookup, PERSISTED rather than trusted to recomputation.

    ⚠️ MEASURED HAZARD, not a hypothetical. `ks_neighborhood.build_neighborhood` selects
    neighbours with `np.argsort(dist)[:10]`, and on this probe almost every channel has
    distance ties. numpy's default argsort is quicksort, which is NOT stable, so the ORDER
    inside a row is environment-dependent:

        numpy 1.23.5 vs 1.26.4 on AL032 -> only 45 / 384 rows identical
        all 339 differing rows hold the SAME SET of 10 channels, in a different order

    (His `sltnn/data.py` refuses to recompute for exactly this reason: 382/384 channels have
    ties, two of his environments agreed on 32/384 rows, and the mispairing moved 41.8% of
    slots by up to 80 um while being invisible to validation.)

    Why it matters here: the staged waveforms were cropped with the staging job's lookup, so
    slot j of a stored waveform IS `lookup[peak, j]` only for THAT lookup. The encoder is
    permutation-invariant across the 10 contacts, so a permutation applied to BOTH Y and geom
    is harmless -- but recomputing geometry alone, under a different numpy, silently pairs
    each contact's waveform with another contact's coordinates.

    Every sbatch in `ks_localization/batch_files` pins the same interpreter, so the pipeline
    has been self-consistent so far. That is a convention, not a guarantee. This function
    turns it into one: first call writes the lookup, every later call verifies it.
    """
    live = np.asarray(rec.channel_lookup, np.int64)
    store = Path(store) if store is not None else slot_store_for(getattr(rec, "animal", "AL032"))
    if not store.exists():
        np.save(store, live)
        if verbose:
            print(f"channel lookup: no stored copy, wrote {store.name} "
                  f"({live.shape[0]} channels x {live.shape[1]} slots)", flush=True)
        return live
    saved = np.load(store).astype(np.int64)
    if saved.shape != live.shape:
        raise SystemExit(f"stored channel lookup is {saved.shape}, this run computed "
                         f"{live.shape} -- refusing to proceed")
    if not np.array_equal(saved, live):
        nrow = int((saved != live).any(1).sum())
        same_set = all(set(saved[i]) == set(live[i])
                       for i in np.flatnonzero((saved != live).any(1)))
        raise SystemExit(
            f"CHANNEL LOOKUP MISMATCH: {nrow}/{len(saved)} rows differ from {store}.\n"
            f"  same 10 channels per row, different order: {same_set}\n"
            f"  This is the argsort tie-instability. The staged waveforms were cropped\n"
            f"  with the STORED order, so continuing would pair each contact's waveform\n"
            f"  with another contact's coordinates. Run under the pipeline interpreter\n"
            f"  (numpy {np.__version__} here) or re-stage. See resolve_channel_lookup.")
    if verbose:
        print(f"channel lookup: matches {store.name} (all {len(saved)} rows)", flush=True)
    return saved


def encoder_geometry(channel_locations: np.ndarray, channel_lookup: np.ndarray,
                     mode: str = "peak") -> np.ndarray:
    """(C_probe, 10, 2) float32 physical contact offsets, the encoder's geometry tokens.

    ⚠️ ENCODER-ONLY. The decoder keeps the dictionary's own centroid-anchored footprints;
    `exp_model`'s docstring is explicit that mixing the two frames silently moves every
    source. `mode` must match the checkpoint's `cfg.geom_mode`, which `load_arm` asserts.
    """
    ch = np.asarray(channel_locations, np.float32)[:, :2]
    nb = ch[np.asarray(channel_lookup)]                            # (C,10,2)
    if mode == "peak":
        g = nb - ch[:, None, :]
    elif mode == "centroid":
        g = nb - nb.mean(1, keepdims=True)
    elif mode == "none":
        g = np.zeros_like(nb)
    else:
        raise ValueError(f"unknown geom mode {mode!r}")
    return np.ascontiguousarray(g, np.float32)


def geometry_report(channel_locations: np.ndarray, channel_lookup: np.ndarray,
                    geom_scale: float = 50.0) -> dict:
    """Surface the NP1.0 -> NP2.0 shift instead of letting it pass silently.

    Geometry is the largest single effect in his ablation (`NN/v3/exp/RESULTS.md`: removing
    it costs -0.217 dom_r), and it is the one model input whose DISTRIBUTION changes when the
    probe changes. These numbers belong in the run log.
    """
    g = encoder_geometry(channel_locations, channel_lookup, "peak")
    out = {
        "al032_peak_x": [float(g[..., 0].min()), float(g[..., 0].max())],
        "al032_peak_y": [float(g[..., 1].min()), float(g[..., 1].max())],
        "np1_peak_x": [-48.0, 48.0],      # measured from his results_raw geometry
        "np1_peak_y": [-80.0, 80.0],
        "geom_scale": float(geom_scale),
    }
    print("geometry: AL032 (NP2.0) peak-frame neighbourhood "
          f"x [{out['al032_peak_x'][0]:.0f},{out['al032_peak_x'][1]:.0f}] "
          f"y [{out['al032_peak_y'][0]:.0f},{out['al032_peak_y'][1]:.0f}] um", flush=True)
    print("          trained on NP1.0      peak-frame neighbourhood "
          "x [-48,48] y [-80,80] um", flush=True)
    print("   ⚠️  the geometry embedding is being evaluated OFF-DISTRIBUTION. geom_scale is "
          "a fixed\n       physical scale by design, so the pitch difference reaches the "
          "network undistorted --\n       which is intended, but untested for NP2.0.", flush=True)
    return out


# --------------------------------------------------------------------------- #
def load_v4_arm(ckpt_path, dic, device: str = "cpu",
                nnls_sweeps: int | None = None, verbose: bool = True,
                his_src: "Path | str | None" = None, animal: str = "AL032"):
    """Instantiate `V4Net` from one of OUR NN4 checkpoints (train_nn4_al032.py).

    The v4 counterpart of `load_arm`, and deliberately a SEPARATE function: `load_arm`'s
    whole job is to police a TRANSFER -- it drops the checkpoint's probe-dependent buffers
    and asserts that `cpos`/`omega` reproduce the ones his weights were trained against.
    None of that applies here. An NN4 checkpoint was fitted on AL032 against OUR rebuild,
    so every buffer in it is already ours and the right thing is to load it whole.

    ⚠️ The dictionary is NOT a free choice at inference. `pos = cpos[idn]` is a one-hot over
    the dictionary the network was TRAINED against, so `dic.tag` must match the checkpoint's
    `dictionary_tag`; a different dictionary silently re-labels every source. Asserted.

    `his_src`: a pinned copy of his NN4 source (e.g. `vendor/nn4_v4_43c256bc4b42`), imported
    through `train_nn4_al032.load_his_nn4`, which asserts every module came from it. None =
    his LIVE tree, which has drifted from what our checkpoints were trained with more than
    once; pass the source recorded in the checkpoint's provenance whenever there is one.

    CROSS-ANIMAL (added 2026-09-30). `foot` and `cfg_id` are per-probe index tables built from
    the recording's channel positions, not learned weights. When the checkpoint was trained
    on a different animal (`provenance["animal"]`, default "AL032" for older checkpoints)
    than `animal`, they are dropped from the state dict so the tables rebuilt for THIS probe
    (in `dic`) are used; everything learned (weights, omega, cpos) still loads. On the same
    animal the checkpoint loads whole, exactly as before.

    Returns (model, cfg, info), matching `load_arm`.
    """
    add_nn_to_path()
    his_hashes = None
    if his_src is not None:
        from train_nn4_al032 import load_his_nn4                 # noqa: E402
        V4Config, V4Net, _cb, _rep, his_hashes = load_his_nn4(Path(his_src))
    else:
        v4 = SLT_ICLR / "NN" / "v4"
        if str(v4) not in sys.path:
            sys.path.insert(0, str(v4))
        from v4_model import V4Net, V4Config                     # noqa: E402  (pure torch)

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = V4Config(**ck["cfg"])
    if nnls_sweeps is not None:
        cfg.nnls_sweeps = int(nnls_sweeps)

    trained_on = str(ck.get("dictionary_tag", ""))
    if trained_on and str(dic.tag) != trained_on:
        raise SystemExit(
            f"this checkpoint was trained against dictionary {trained_on!r} but the "
            f"loaded dictionary is {dic.tag!r}. `pos = cpos[idn]` is a one-hot INTO that "
            f"dictionary, so every source_index would be re-labelled. Pass --dict-tag "
            f"{trained_on}.")
    if cfg.N != dic.n_candidates:
        raise ValueError(f"checkpoint expects N={cfg.N} spatial atoms, dictionary has "
                         f"{dic.n_candidates}")

    model = V4Net(cfg, np.asarray(dic.footprints), np.asarray(dic.candidate_pos),
                  np.asarray(dic.cfg_id_by_channel),
                  ck["omega"], ck["phi"], ck["assign"])
    sd = dict(ck["model"])
    trained_animal = str(ck.get("provenance", {}).get("animal", "AL032"))
    cross = trained_animal != str(animal)
    if cross:
        for k in ("foot", "cfg_id"):
            sd.pop(k, None)
        if "cpos" in sd and not np.allclose(np.asarray(sd["cpos"].cpu()), np.asarray(dic.candidate_pos), atol=1e-4):
            raise SystemExit("cross-animal load: checkpoint cpos differs from the dictionary's candidate_pos")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if cross:
        missing = [m for m in missing if m not in ("foot", "cfg_id")]
    if verbose:
        if cross:
            print(f"  cross-animal: trained on {trained_animal}, applied to {animal} -- probe tables "
                  f"foot {tuple(model.foot.shape)} / cfg_id rebuilt for {animal}", flush=True)
        cpos = np.asarray(dic.candidate_pos)
        print(f"  v4 checkpoint: cycle {ck.get('cycle')} step {ck.get('step')} "
              f"teach={ck.get('teach')!r} M={cfg.M}", flush=True)
        print(f"  dictionary {dic.tag}: {len(cpos)} atoms, "
              f"{len(np.unique(np.round(cpos, 3), axis=0))} DISTINCT positions -- this is "
              f"the model's entire spatial resolution", flush=True)
        if missing:
            print(f"  ⚠️  {len(missing)} missing keys in state_dict: {list(missing)[:6]}",
                  flush=True)
        if unexpected:
            print(f"  ⚠️  {len(unexpected)} unexpected keys: {list(unexpected)[:6]}",
                  flush=True)
    model.to(device).eval()
    info = {"cfg": dict(ck["cfg"]), "cycle": ck.get("cycle"), "step": ck.get("step"),
            "teach": ck.get("teach"), "gamma": ck.get("gamma"),
            "t_ref": ck.get("t_ref"), "cone_deg": ck.get("cone_deg"),
            "dictionary_tag": trained_on, "provenance": ck.get("provenance", {}),
            "trained_animal": trained_animal, "applied_animal": str(animal),
            "his_src": str(his_src) if his_src is not None else "LIVE:" + str(SLT_ICLR / "NN" / "v4"),
            "his_sha256": his_hashes}
    return model, cfg, info


def load_arm(ckpt_path, dic, omega: np.ndarray, device: str = "cpu",
             nnls_sweeps: int | None = None, verbose: bool = True):
    """Instantiate `V3Net` from one ablation-arm checkpoint, wired to the NP2.0 dictionary.

    Returns (model, cfg, info). The checkpoint's own `cfg` carries every ablation switch,
    so nothing here needs to know which axis the arm changed.
    """
    add_nn_to_path()
    from exp_model import V3Net, V3Config                    # noqa: E402  (pure torch)

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = V3Config(**ck["cfg"])
    if nnls_sweeps is not None:
        cfg.nnls_sweeps = int(nnls_sweeps)

    if cfg.N != dic.n_candidates:
        raise ValueError(f"checkpoint expects N={cfg.N} spatial atoms, dictionary has "
                         f"{dic.n_candidates}")
    if cfg.M != omega.shape[0]:
        raise ValueError(f"checkpoint expects M={cfg.M} atoms, omega has {omega.shape[0]}")
    dC, dT = int(dic.footprints.shape[1]), int(omega.shape[1])
    if (cfg.C, cfg.T) != (dC, dT):
        raise ValueError(f"checkpoint expects (C,T)=({cfg.C},{cfg.T}), dictionary/omega "
                         f"give ({dC},{dT})")

    model = V3Net(cfg, np.asarray(dic.footprints), np.asarray(dic.candidate_pos),
                  np.asarray(dic.cfg_id_by_channel), omega)

    # `foot`, `cpos`, `cfg_id` and `omega` are registered BUFFERS, so the checkpoint carries
    # his NP1.0 build of all four. Two are geometry-dependent and must stay ours; the other
    # two are probe-independent and are a free correctness check on our rebuild.
    sd = dict(ck["model"])
    probe_dependent = ("foot", "cfg_id")
    dropped = {k: sd.pop(k) for k in probe_dependent if k in sd}
    if verbose and dropped:
        for k, v in dropped.items():
            print(f"  buffer {k!r}: keeping OUR NP2.0 build "
                  f"{tuple(getattr(model, k).shape)}, ignoring the checkpoint's "
                  f"{tuple(v.shape)}", flush=True)

    # These two SHOULD be bit-identical: same dictionary file, same reference fit, and the
    # monopole_id depth fix applied on both sides. If they are not, our rebuild has diverged
    # from the one the weights were trained against and the run is not a clean transfer.
    for k in ("cpos", "omega"):
        if k not in sd:
            continue
        theirs = sd.pop(k).cpu().numpy()
        ours = getattr(model, k).cpu().numpy()
        if theirs.shape != ours.shape:
            raise ValueError(f"buffer {k!r}: checkpoint {theirs.shape} vs ours {ours.shape}")
        err = float(np.max(np.abs(theirs - ours)))
        if err > 1e-5:
            raise ValueError(
                f"buffer {k!r} differs from the checkpoint by {err:.3e} -- our dictionary "
                f"rebuild does not reproduce the one these weights were trained against")
        if verbose:
            print(f"  buffer {k!r}: matches the checkpoint (max |diff| {err:.3e})", flush=True)

    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [m for m in missing if m not in probe_dependent + ("cpos", "omega")]
    if missing or unexpected:
        raise ValueError(f"state_dict mismatch -- missing {missing}, unexpected {unexpected}")
    model.to(device).eval()

    info = {"step": int(ck.get("step", -1)), "VE_val": float(ck.get("VE", float("nan"))),
            "geom_mode": cfg.geom_mode, "R": cfg.R, "M": cfg.M, "N": cfg.N,
            "tau_max": cfg.tau_max, "lag_per_atom": cfg.lag_per_atom,
            "lag_quantise": cfg.lag_quantise, "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads, "cond_on_n": cfg.cond_on_n, "min_sep": cfg.min_sep,
            "nnls_sweeps": cfg.nnls_sweeps}
    if verbose:
        print(f"arm {Path(ckpt_path).parent.name}/{Path(ckpt_path).name}: step {info['step']} "
              f"val VE {info['VE_val']:.4f}", flush=True)
        print(f"  R={cfg.R} M={cfg.M} N={cfg.N} geom={cfg.geom_mode} tau_max={cfg.tau_max} "
              f"per_atom={cfg.lag_per_atom} quantise={cfg.lag_quantise} "
              f"L={cfg.n_layers} H={cfg.n_heads} cond={cfg.cond_on_n} "
              f"min_sep={cfg.min_sep} nnls={cfg.nnls_sweeps}", flush=True)
    return model, cfg, info


# --------------------------------------------------------------------------- #
def waveform_batch(rec, rows: np.ndarray, device: str = "cpu") -> torch.Tensor:
    """(B,10,90) float32 on `device`, on the SLT's array contract.

    Reproduces `sltnn.data.SpikeSet.__getitem__` exactly:  stored microvolts / 100.0, then
    per-channel per-spike DC removal. Our staged memmaps are already the same substrate
    (bandpass 300-6000 + global median CMR, distance-ordered 10 slots, float32) -- see any
    `runs_waveforms/<session>/recmeta_bandpass_cmr.json`.
    """
    Y = np.asarray(rec.waveforms[np.asarray(rows, np.int64)], np.float32) / 100.0
    t = torch.from_numpy(Y).to(device)
    return t - t.mean(dim=-1, keepdim=True)
