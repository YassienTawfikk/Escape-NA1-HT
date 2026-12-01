"""Unit tests of spot-first patch sampling (src/nnunet/nnUNetTrainer_SpotFirst.py) on synthetic segmentations.

No patient data, no training, no GPU: small numpy volumes written in nnU-Net's preprocessed format in a temporary
folder. nnU-Net's own code is used as it is (nnUNetDataset, nnUNetDataLoader3D and its get_bbox, the preprocessor's
_sample_foreground_locations, batchgenerators' multiprocess augmenter), so the tests show what the training will do.
  1. Spots: the right 26-connected components (corner and edge contacts join, nnU-Net's -1 label is not bleed),
     the same components as SimpleITK's fully connected labelling used by 09-error-analysis.py, and a file round trip.
  2. Equal chance: over many draws every spot is the centre equally often, whatever its size, and every voxel of a
     spot equally often; nnU-Net's own rule is shown alongside.
  3. Patches: through nnU-Net's loader (batch 2, oversampling 0.33), sample 0 stays random and sample 1 is forced;
     every forced patch holds its centre voxel and bleed, starts no lower than nnU-Net's bound and overlaps the
     image, including spots at the image's corners and an image thinner than the patch.
  4. One spot: the forced patch is drawn as before (same voxels, same distribution of patch positions).
  5. No spot: nnU-Net's own class_locations are kept. A shape that differs from the index stops the training.
  6. The trainer: only the training dataset is spot-first; the validation dataset is nnU-Net's own; it refuses a
     missing index or one made from another folder; nnU-Net finds the new trainers and still finds the study's.
  7. nnU-Net's multiprocess augmentation workers use the spot-first dataset.
Usage, with the venv active and after 'bash src/nnunet/install-spotfirst.sh':
    python studies/spot-first-sampling/tests/spot-first-unit-tests.py
Ends with "SPOT-FIRST UNIT TESTS PASSED". If any step takes more than 10 minutes, Python prints where every thread
is (faulthandler) and stops with an error, so a stall never uses up a job's time limit.
"""
import sys
sys.dont_write_bytecode = True
import faulthandler
WATCHDOG_S = 600    # a step that runs longer than this prints where every thread is, then stops the tests
faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
print(f"{__import__('time').strftime('%H:%M:%S')} loading nnU-Net and making the synthetic cases", flush=True)
import importlib.util
import json
import os
import pickle
import tempfile
import time
import traceback
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import stats

CODE = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("spot_first", CODE / "src/nnunet/nnUNetTrainer_SpotFirst.py")
SF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SF)

from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
from nnunetv2.training.dataloading.data_loader_3d import nnUNetDataLoader3D
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDataset
from nnunetv2.utilities.label_handling.label_handling import LabelManager

LABELS = LabelManager({"background": 0, "bleed": 1}, regions_class_order=None)
INITIAL_PATCH, FINAL_PATCH = (40, 72, 72), (32, 64, 64)    # the training loader samples the larger initial patch
P_VALUE = 1e-4                                               # a fair draw fails a test about once in 10,000 runs
WORK = Path(tempfile.mkdtemp(prefix="spotfirst-unit-"))


# ---- synthetic cases in nnU-Net's preprocessed format ----

def write_case(folder, key, seg3d):
    """<key>.npz (data, seg as (1, z, y, x)), its unpacked .npy files, and <key>.pkl (class_locations as nnU-Net's
    preprocessor makes them)."""
    folder.mkdir(parents=True, exist_ok=True)
    seg = seg3d[None].astype(np.int8)
    data = np.random.RandomState(0).normal(size=seg.shape).astype(np.float32)
    np.savez_compressed(folder / f"{key}.npz", data=data, seg=seg)
    np.save(folder / f"{key}.npy", data)             # unpacked, as nnU-Net does before training
    np.save(folder / f"{key}_seg.npy", seg)
    props = {"class_locations": DefaultPreprocessor._sample_foreground_locations(seg, [1], seed=1234),
             "spacing": [2.5, 0.5, 0.5]}
    with open(folder / f"{key}.pkl", "wb") as f:
        pickle.dump(props, f)


def write_index(data_folder, index_folder, keys):
    index_folder.mkdir(parents=True, exist_ok=True)
    cases = {}
    for k in keys:
        with np.load(data_folder / f"{k}.npz") as z:
            seg = z["seg"][0]
        voxels, offsets = SF.find_spots(seg == 1)
        SF.write_spot_file(str(index_folder / f"{k}.npz"), voxels, offsets, seg.shape)
        cases[k] = {"shape": list(seg.shape), "foreground_voxels": int(offsets[-1]), "spots": len(offsets) - 1}
    info = {"preprocessed_folder": str(data_folder.resolve()), "cases": cases}
    (index_folder / SF.INDEX_FILE).write_text(json.dumps(info), encoding="utf-8")


def box(seg, lo, size, value=1):
    seg[tuple(slice(a, a + b) for a, b in zip(lo, size))] = value


def blob(seg, center, n_voxels):
    """A connected spot of exactly n_voxels, grown in C order from a corner of a box around center."""
    side = int(np.ceil(n_voxels ** (1 / 3))) + 1
    lo = [max(0, c - side // 2) for c in center]
    coords = np.argwhere(np.ones((side, side, side), bool))[:n_voxels] + lo
    seg[tuple(coords.T)] = 1


def nnunet_like_border(seg):
    """nnU-Net marks voxels outside the cropped head with -1: never bleed."""
    seg[:, :2, :] = -1
    seg[:, :, :2] = -1


# Case "many": four spots of 1, 8, 1,000 and 15,000 voxels (nnU-Net's class_locations hold only 10,000 voxels).
# Case "corners": one-voxel spots at opposite corners and an edge, plus a mid-size spot.
# Case "thin": 20 slices, thinner than the patch (32 / 40 slices): padding on both sides.
# Case "one_small": a single spot of 500 voxels. "one_large": a single spot of 20,000 voxels. "none": no bleed.
def make_cases(folder):
    seg = np.zeros((60, 100, 100), np.int8)
    nnunet_like_border(seg)
    seg[10, 10, 10] = 1
    box(seg, (20, 20, 70), (2, 2, 2))
    blob(seg, (30, 50, 50), 1000)
    blob(seg, (40, 70, 20), 15000)
    write_case(folder, "many", seg)

    seg = np.zeros((48, 90, 80), np.int8)
    seg[0, 0, 0] = 1
    seg[47, 89, 79] = 1
    seg[47, 0, 40] = 1
    blob(seg, (24, 45, 40), 300)
    write_case(folder, "corners", seg)

    seg = np.zeros((20, 80, 80), np.int8)
    seg[19, 40, 40] = 1
    blob(seg, (5, 20, 60), 200)
    write_case(folder, "thin", seg)

    seg = np.zeros((50, 90, 90), np.int8)
    blob(seg, (25, 45, 45), 500)
    write_case(folder, "one_small", seg)

    seg = np.zeros((60, 100, 100), np.int8)
    blob(seg, (30, 50, 50), 20000)
    write_case(folder, "one_large", seg)

    seg = np.zeros((40, 80, 80), np.int8)
    nnunet_like_border(seg)
    write_case(folder, "none", seg)
    return ["corners", "many", "none", "one_large", "one_small", "thin"]


DATA = WORK / "Dataset999_Test" / "nnUNetPlans_3d_fullres"
INDEX = WORK / "spot_index"
KEYS = make_cases(DATA)
write_index(DATA, INDEX, KEYS)


def spot_dataset(keys):
    return SF.nnUNetDatasetSpotFirst(str(DATA), list(keys), spot_index_folder=str(INDEX), foreground_label=1)


class RecordingLoader(nnUNetDataLoader3D):
    """nnU-Net's 3D loader as it is; it only records what its own get_bbox was given and returned."""
    def __init__(self, *args, **kwargs):
        self.calls = []
        super().__init__(*args, **kwargs)

    def get_bbox(self, data_shape, force_fg, class_locations, overwrite_class=None, verbose=False):
        lbs, ubs = super().get_bbox(data_shape, force_fg, class_locations, overwrite_class, verbose)
        self.calls.append((bool(force_fg), class_locations, tuple(data_shape), lbs, ubs))
        return lbs, ubs


def loader(dataset):
    return RecordingLoader(dataset, 2, INITIAL_PATCH, FINAL_PATCH, LABELS, oversample_foreground_percent=0.33,
                           sampling_probabilities=None, pad_sides=None, transforms=None)


def forced_centres(dl, n_batches):
    """Runs nnU-Net's generate_train_batch; returns the forced patches' (case, centre voxel, lbs, shape) and checks
    the batch holds bleed in each forced patch."""
    out = []
    for _ in range(n_batches):
        dl.calls.clear()
        batch = dl.generate_train_batch()
        assert len(dl.calls) == 2
        for j, (force, cl, shape, lbs, ubs) in enumerate(dl.calls):
            if force:
                v = np.asarray(cl[1])
                out.append((batch["keys"][j], tuple(int(x) for x in v[0, 1:]) if len(v) == 1 else None, tuple(lbs),
                            shape, (batch["target"][j] == 1).any()))
    return out


def chi_square_uniform(counts):
    counts = np.asarray(counts, float)
    return stats.chisquare(counts).pvalue


# ---- 1. spots ----

def test_find_spots_known_layout():
    seg = np.zeros((20, 20, 20), np.int8)
    box(seg, (2, 2, 2), (3, 3, 3))          # 27 voxels
    seg[10, 10, 10] = seg[11, 11, 11] = 1   # touch at a corner only: one spot under 26-connectivity
    seg[15, 2, 2] = seg[16, 3, 2] = 1       # touch along an edge only: one spot
    seg[18, 18, 18] = 1                     # alone
    seg[0, 15:20, 15:20] = -1               # nnU-Net's outside-the-head label: not bleed
    voxels, offsets = SF.find_spots(seg == 1)
    sizes = sorted(np.diff(offsets).tolist())
    assert sizes == [1, 2, 2, 27], sizes
    assert offsets[0] == 0 and offsets[-1] == (seg == 1).sum() == len(voxels)
    assert voxels.dtype == np.int16 and voxels.shape[1] == 3
    got = {tuple(v) for v in voxels.tolist()}
    assert got == {tuple(v) for v in np.argwhere(seg == 1).tolist()} and len(got) == len(voxels), "voxels differ"
    for s in range(len(offsets) - 1):               # every listed spot is connected and holds whole components
        part = voxels[offsets[s]:offsets[s + 1]]
        if {tuple(v) for v in part.tolist()} == {(10, 10, 10), (11, 11, 11)}:
            break
    else:
        raise AssertionError("the corner-touching voxels are not one spot")
    v0, o0 = SF.find_spots(np.zeros((5, 6, 7), bool))
    assert len(v0) == 0 and o0.tolist() == [0], "an empty segmentation must give no spot"
    return "4 spots (27, 2 by a corner, 2 by an edge, 1); -1 ignored; empty volume gives 0 spots"


def test_find_spots_matches_09_definition():
    import SimpleITK as sitk
    rng = np.random.RandomState(620)
    total = 0
    for _ in range(25):
        fg = rng.rand(24, 30, 30) < rng.uniform(0.02, 0.12)
        voxels, offsets = SF.find_spots(fg)
        ours = {frozenset(map(tuple, voxels[offsets[s]:offsets[s + 1]].tolist())) for s in range(len(offsets) - 1)}
        lab = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(fg.astype(np.uint8)), True))
        theirs = {frozenset(map(tuple, np.argwhere(lab == k).tolist())) for k in range(1, lab.max() + 1)}
        assert ours == theirs, "components differ from SimpleITK's fully connected labelling"
        total += len(ours)
    return f"25 random volumes, {total} spots: identical to SimpleITK ConnectedComponent(fullyConnected=True)"


def test_spot_file_round_trip():
    seg = np.zeros((9, 9, 9), bool)
    seg[1, 1, 1] = seg[5:7, 5:7, 5:7] = True
    v, o = SF.find_spots(seg)
    path = WORK / "roundtrip.npz"
    SF.write_spot_file(str(path), v, o, seg.shape)
    v2, o2, shape = SF.read_spot_file(str(path))
    assert np.array_equal(v, v2) and np.array_equal(o, o2) and shape == (9, 9, 9)
    assert not Path(f"{path}.partial").exists()
    return "voxels, offsets and shape read back unchanged"


# ---- 2. equal chance ----

def test_every_spot_equally_often():
    np.random.seed(620)
    ds = spot_dataset(["many"])
    voxels, offsets, shape = SF.read_spot_file(str(INDEX / "many.npz"))
    sizes = np.diff(offsets)
    n = 40000
    spots = Counter(ds.draw("many", shape)[0] for _ in range(n))
    counts = [spots[s] for s in range(len(sizes))]
    p = chi_square_uniform(counts)
    assert p > P_VALUE, f"spot counts {counts} (sizes {sizes.tolist()}): chi-square p = {p:.2g}"
    # nnU-Net's own rule on the same case: the share of each spot among its class_locations
    with open(DATA / "many.pkl", "rb") as f:
        locs = pickle.load(f)["class_locations"][1]
    lin = np.ravel_multi_index(tuple(voxels.T.astype(np.int64)), shape)
    order = np.argsort(lin)
    spot_of_voxel = np.repeat(np.arange(len(sizes)), sizes)[order]
    loc_spot = spot_of_voxel[np.searchsorted(lin[order], np.ravel_multi_index(tuple(locs[:, 1:].T), shape))]
    old = np.bincount(loc_spot, minlength=len(sizes)) / len(locs)
    new = np.array(counts) / n
    assert old[np.argmin(sizes)] < 0.01 and abs(new[np.argmin(sizes)] - 0.25) < 0.01
    # load_case hands nnU-Net exactly one voxel of the case's bleed
    for _ in range(200):
        _, seg, props = ds.load_case("many")
        cl = props["class_locations"]
        assert list(cl) == [1] and cl[1].shape == (1, 4) and cl[1][0, 0] == 0 and seg[tuple(cl[1][0])] == 1
    return (f"spot sizes {sizes.tolist()} voxels; spot-first shares {', '.join(f'{x:.3f}' for x in new)} "
            f"(p = {p:.2f}); nnU-Net's rule {', '.join(f'{x:.4f}' for x in old)}")


def test_every_voxel_of_a_spot_equally_often():
    np.random.seed(621)
    ds = spot_dataset(["many"])
    voxels, offsets, shape = SF.read_spot_file(str(INDEX / "many.npz"))
    s8 = int(np.where(np.diff(offsets) == 8)[0][0])
    seen = Counter()
    for _ in range(40000):
        s, v, _ = ds.draw("many", shape)
        if s == s8:
            seen[tuple(int(x) for x in v)] += 1
    members = {tuple(v) for v in voxels[offsets[s8]:offsets[s8 + 1]].tolist()}
    assert set(seen) == members, "draws fell outside the chosen spot or missed some of its voxels"
    p = chi_square_uniform(list(seen.values()))
    assert p > P_VALUE, f"voxel counts {sorted(seen.values())}: p = {p:.2g}"
    return f"8-voxel spot drawn {sum(seen.values())} times, every voxel used (p = {p:.2f})"


# ---- 3. patches through nnU-Net's loader ----

def test_forced_patch_only_and_inside():
    np.random.seed(622)
    keys = ["corners", "many", "thin"]
    dl = loader(spot_dataset(keys))
    assert [dl.get_do_oversample(j) for j in range(2)] == [False, True], "batch 2 / 0.33: sample 1 forced"
    n_forced = n_random = 0
    for _ in range(1500):
        dl.calls.clear()
        batch = dl.generate_train_batch()
        assert [c[0] for c in dl.calls] == [False, True]
        for j, (force, cl, shape, lbs, ubs) in enumerate(dl.calls):
            need = dl.need_to_pad.copy()
            for d in range(3):
                if need[d] + shape[d] < dl.patch_size[d]:
                    need[d] = dl.patch_size[d] - shape[d]
            lo = [-need[d] // 2 for d in range(3)]
            hi = [shape[d] + need[d] // 2 + need[d] % 2 - dl.patch_size[d] for d in range(3)]
            assert all(ubs[d] - lbs[d] == dl.patch_size[d] for d in range(3))
            assert all(lbs[d] < shape[d] and ubs[d] > 0 for d in range(3)), "patch does not overlap the image"
            if force:
                v = cl[1][0, 1:]
                assert all(lbs[d] <= v[d] < ubs[d] for d in range(3)), "centre voxel outside its patch"
                assert all(lbs[d] >= lo[d] for d in range(3)), "below nnU-Net's lower bound"
                assert all(lbs[d] == max(lo[d], int(v[d]) - dl.patch_size[d] // 2) for d in range(3)), \
                    "not nnU-Net's centring"
                assert (batch["target"][j] == 1).any(), "forced patch without bleed"
                n_forced += 1
            else:
                assert all(lo[d] <= lbs[d] <= hi[d] for d in range(3)), "random patch outside nnU-Net's range"
                n_random += 1
    return (f"{n_forced} forced patches: each holds its centre voxel and bleed, starts at nnU-Net's centring and "
            f"lower bound, overlaps the image (corner spots and a 20-slice image included); {n_random} random "
            "patches within nnU-Net's range")


# ---- 4. one spot ----

def test_single_small_spot_as_before():
    np.random.seed(623)
    with open(DATA / "one_small.pkl", "rb") as f:
        locs = pickle.load(f)["class_locations"][1]
    voxels, offsets, _ = SF.read_spot_file(str(INDEX / "one_small.npz"))
    assert len(offsets) == 2, "expected one spot"
    assert {tuple(v) for v in locs[:, 1:].tolist()} == {tuple(v) for v in voxels.tolist()}, \
        "class_locations should hold all voxels of a spot below 10,000 voxels"
    old = Counter(c[2] for c in forced_centres(loader(nnUNetDataset(str(DATA), ["one_small"])), 6000))
    new = Counter(c[2] for c in forced_centres(loader(spot_dataset(["one_small"])), 6000))
    cats = sorted(set(old) | set(new))
    table = np.array([[old[c] for c in cats], [new[c] for c in cats]])
    p = stats.chi2_contingency(table)[1]
    assert p > P_VALUE, f"patch positions differ between the rules: p = {p:.2g}"
    return f"500-voxel spot: same voxels as class_locations; patch positions old vs new p = {p:.2f} (6,000 each)"


def test_single_large_spot_as_before():
    np.random.seed(624)
    old = np.array([c[2] for c in forced_centres(loader(nnUNetDataset(str(DATA), ["one_large"])), 8000)], float)
    new = np.array([c[2] for c in forced_centres(loader(spot_dataset(["one_large"])), 8000)], float)
    sd = old.std(axis=0)
    diff = np.abs(old.mean(axis=0) - new.mean(axis=0)) / sd
    ratio = new.std(axis=0) / sd
    assert (diff < 0.07).all() and (np.abs(ratio - 1) < 0.07).all(), f"mean shift {diff}, SD ratio {ratio}"
    return (f"20,000-voxel spot (nnU-Net keeps a 10,000-voxel sample): patch position mean shift "
            f"{', '.join(f'{x:.3f}' for x in diff)} SD, SD ratio {', '.join(f'{x:.3f}' for x in ratio)}")


# ---- 5. no spot, wrong shape ----

def test_case_without_spot_keeps_nnunet_rule():
    np.random.seed(625)
    ds = spot_dataset(["none"])
    _, seg, props = ds.load_case("none")
    with open(DATA / "none.pkl", "rb") as f:
        original = pickle.load(f)["class_locations"]
    assert list(props["class_locations"]) == list(original) and len(props["class_locations"][1]) == 0
    dl = loader(ds)
    for _ in range(50):
        dl.generate_train_batch()
    return "class_locations unchanged (empty); nnU-Net's loader falls back to a random patch"


def test_shape_mismatch_stops():
    ds = spot_dataset(["many"])
    try:
        ds.draw("many", (1, 2, 3))
    except RuntimeError as e:
        assert "rebuild the index" in str(e)
        return "a segmentation whose shape differs from the index stops the training"
    raise AssertionError("no error on a shape mismatch")


# ---- 6. the trainer ----

class _StubTrainer:
    """The parts of nnUNetTrainer that _SpotFirstSampling uses; get_tr_and_val_datasets as nnU-Net builds them."""
    def __init__(self, folder):
        self.preprocessed_dataset_folder = str(folder)
        self.folder_with_segs_from_previous_stage = None
        self.is_cascaded = False
        self.label_manager = LABELS
        self.configuration_manager = SimpleNamespace(patch_size=list(FINAL_PATCH))
        self.log = []

    def print_to_log_file(self, *args, **kwargs):
        self.log.append(" ".join(str(a) for a in args))

    def get_tr_and_val_datasets(self):
        return (nnUNetDataset(self.preprocessed_dataset_folder, ["corners", "many", "thin"]),
                nnUNetDataset(self.preprocessed_dataset_folder, ["one_small", "one_large"]))


class _Stub(SF._SpotFirstSampling, _StubTrainer):
    pass


def test_trainer_wiring():
    old = os.environ.get(SF.ENV_INDEX)
    try:
        t = _Stub(DATA)
        os.environ.pop(SF.ENV_INDEX, None)
        try:
            t.get_tr_and_val_datasets()
            raise AssertionError("started without ENSF_SPOT_INDEX")
        except RuntimeError:
            pass
        other = WORK / "other_index"
        other.mkdir(exist_ok=True)
        (other / SF.INDEX_FILE).write_text(json.dumps({"preprocessed_folder": str(WORK), "cases": {}}))
        os.environ[SF.ENV_INDEX] = str(other)
        try:
            t.get_tr_and_val_datasets()
            raise AssertionError("accepted an index made from another folder")
        except RuntimeError:
            pass
        os.environ[SF.ENV_INDEX] = str(INDEX)
        tr, val = t.get_tr_and_val_datasets()
        assert isinstance(tr, SF.nnUNetDatasetSpotFirst) and sorted(tr.keys()) == ["corners", "many", "thin"]
        assert type(val) is nnUNetDataset and sorted(val.keys()) == ["one_large", "one_small"]
        assert any("Spot-first sampling" in line for line in t.log)
    finally:
        if old is None:
            os.environ.pop(SF.ENV_INDEX, None)
        else:
            os.environ[SF.ENV_INDEX] = old
    return "training dataset spot-first, validation dataset nnU-Net's own; missing or foreign index refused"


def test_installed_trainers():
    import nnunetv2
    from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs import nnUNetTrainer_250epochs
    from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
    folder = os.path.join(nnunetv2.__path__[0], "training", "nnUNetTrainer")
    new = recursive_find_python_class(folder, "nnUNetTrainer_250epochs_WandB_SpotFirst", "nnunetv2.training.nnUNetTrainer")
    assert new is not None, "run 'bash src/nnunet/install-spotfirst.sh' first"
    installed = Path(sys.modules[new.__module__].__file__).read_bytes()
    assert installed == (CODE / "src/nnunet/nnUNetTrainer_SpotFirst.py").read_bytes(), "installed copy is outdated"
    assert issubclass(new, nnUNetTrainer_250epochs) and "__init__" not in vars(new)
    names = [c.__name__ for c in new.__mro__]
    assert names.index("_SpotFirstSampling") < names.index("_WandBLogging") < names.index("nnUNetTrainer_250epochs")
    study = recursive_find_python_class(folder, "nnUNetTrainer_250epochs_WandB", "nnunetv2.training.nnUNetTrainer")
    assert study.__module__.endswith("variants.nnUNetTrainer_WandB")
    return ("nnU-Net finds the installed trainer (same file as the code); it is nnUNetTrainer_250epochs with W&B "
            "and spot-first only; the study's trainer is still found in nnUNetTrainer_WandB.py")


# ---- 7. multiprocess workers ----

def test_multiprocess_workers():
    from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
    trace = WORK / "trace"
    trace.mkdir()
    os.environ[SF.ENV_TRACE] = str(trace)
    try:
        dl = loader(spot_dataset(["many"]))
        mt = NonDetMultiThreadedAugmenter(dl, None, num_processes=2, num_cached=2, seeds=None, pin_memory=False,
                                          wait_time=0.002)
        for _ in range(100):
            batch = next(mt)
            assert (batch["target"][1] == 1).any()
        mt._finish()
        time.sleep(0.5)
    finally:
        os.environ.pop(SF.ENV_TRACE, None)
    files = [f for f in trace.glob("*.txt") if int(f.stem) != os.getpid()]
    draws = [tuple(map(int, line.split())) for f in files for line in f.read_text().split("\n") if line]
    assert len(files) >= 2, f"draws from {len(files)} worker processes, expected 2"
    seen = Counter(s for s, n in draws)
    assert set(seen) == {0, 1, 2, 3}, f"spots drawn: {dict(seen)}"
    return f"2 worker processes made {len(draws)} spot-first draws; all 4 spots drawn ({dict(sorted(seen.items()))})"


TESTS = [test_find_spots_known_layout, test_find_spots_matches_09_definition, test_spot_file_round_trip,
         test_every_spot_equally_often, test_every_voxel_of_a_spot_equally_often, test_forced_patch_only_and_inside,
         test_single_small_spot_as_before, test_single_large_spot_as_before, test_case_without_spot_keeps_nnunet_rule,
         test_shape_mismatch_stops, test_trainer_wiring, test_installed_trainers, test_multiprocess_workers]


def main():
    failed = 0
    t0 = time.time()
    print(f"{time.strftime('%H:%M:%S')} setup done; {len(TESTS)} tests", flush=True)
    for test in TESTS:
        faulthandler.cancel_dump_traceback_later()
        faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
        print(f"{time.strftime('%H:%M:%S')} RUN {test.__name__}", flush=True)
        try:
            print(f"PASS {test.__name__}: {test()}", flush=True)
        except Exception as e:
            failed += 1
            print(f"FAIL {test.__name__}: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
    faulthandler.cancel_dump_traceback_later()
    print()
    if failed:
        print(f"{failed} of {len(TESTS)} SPOT-FIRST UNIT TESTS FAILED (files in {WORK})")
        sys.exit(1)
    print(f"SPOT-FIRST UNIT TESTS PASSED: {len(TESTS)} tests in {time.time() - t0:.0f} s (files in {WORK})")


if __name__ == "__main__":
    main()
