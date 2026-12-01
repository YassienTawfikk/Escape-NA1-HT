"""Spot-first patch sampling for nnU-Net training, added for the ESCAPE-NA1 HT project (exploratory).

What nnU-Net 2.5.1 does: with batch size 2, the second patch of every training batch must contain bleed. Its centre
is a random voxel from the case's class_locations (preprocessing samples up to 10,000 bleed voxels per case, at
least 1%), so a large bleed wins almost every time and a small spot next to it is rarely the centre. The first
patch is random.

What spot-first changes: for that forced patch only, one of the case's bleed spots (26-connected components of the
preprocessed segmentation) is picked with equal chance, then a random voxel inside that spot, and nnU-Net's own
get_bbox centres the patch there. Everything else is nnU-Net's, unchanged: the random patch, the validation loader,
the plans, network, loss, augmentation, the 250-epoch schedule and the final validation.

How: the training cases are read through nnUNetDatasetSpotFirst. Each time nnU-Net's own training loader
(nnUNetDataLoader3D, not changed) loads a case, this dataset hands it, in place of the case's class_locations, one
voxel of one spot of that case: the spot drawn with equal chance, the voxel drawn with equal chance inside it.
nnU-Net's loader reads class_locations only for the forced patch (this dataset has no ignore label), and its
get_bbox centres that patch on the voxel it is given, so only the forced patch changes. A case without any spot
keeps nnU-Net's own class_locations. The random draws use numpy's global generator, as nnU-Net's get_bbox does, so
they work the same in nnU-Net's data-augmentation worker processes.

The spots come from a spot index made once per case from the preprocessed segmentation, on the same array grid as
class_locations (studies/spot-first-sampling/scripts/17-build-spot-index.py). Its folder is given by the environment variable ENSF_SPOT_INDEX;
the trainer refuses to start without it, or when it was made from another preprocessed folder. One file per case:
    <case>.npz   voxels   (n, 3) int16, the (z, y, x) array indices of every bleed voxel, spot after spot
                 offsets  (spots + 1,) int64, spot s holds voxels[offsets[s]:offsets[s + 1]]
                 shape    (3,) int64, the preprocessed segmentation's shape (checked at every load)
and spot_index.json (what it was made from, and each case's shape and counts).

nnU-Net only finds trainers inside its own package, so src/nnunet/install-spotfirst.sh copies this file next to the W&B
trainers (src/nnunet/install.sh) in nnunetv2/training/nnUNetTrainer/variants/. Only nnU-Net 2.5.1 is accepted: what is
said above about nnU-Net's loader was checked in its source.

ENSF_SPOT_TRACE (tests only): a folder; each process that loads a training case then appends one line per draw,
"<spot> <spots in the case>" (no Case ID), to <folder>/<process ID>.txt.
"""
import json
import os
from importlib.metadata import version

import numpy as np
from scipy import ndimage

from batchgenerators.utilities.file_and_folder_operations import isfile, join
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDataset
# The W&B trainers are imported as a module, not by class name: nnU-Net's trainer search takes the first module
# that has an attribute of the wanted name, and this file must never answer a search for the study's trainer.
from nnunetv2.training.nnUNetTrainer.variants import nnUNetTrainer_WandB as _wandb_trainers

NNUNET_VERSION = "2.5.1"
INDEX_FILE = "spot_index.json"
SPOT_STRUCTURE = np.ones((3, 3, 3), dtype=bool)    # 26-connectivity: faces, edges and corners touch
ENV_INDEX = "ENSF_SPOT_INDEX"
ENV_TRACE = "ENSF_SPOT_TRACE"


# ---- the spot index (numpy and scipy only) ----

def find_spots(foreground):
    """Bleed spots of one 3D boolean array: 26-connected components, as 09-error-analysis.py counts them.

    Returns (voxels, offsets): voxels (n, 3) int16 array indices of every foreground voxel, grouped spot by spot
    (spots in scipy's labelling order, voxels in C order inside each spot); offsets (spots + 1,) int64.
    """
    foreground = np.asarray(foreground, dtype=bool)
    if foreground.ndim != 3:
        raise ValueError(f"expected a 3D array, got {foreground.ndim}D")
    if max(foreground.shape) > np.iinfo(np.int16).max:
        raise ValueError(f"array too large for int16 indices: {foreground.shape}")
    labels, n = ndimage.label(foreground, structure=SPOT_STRUCTURE)
    coords = np.argwhere(labels > 0)
    spot_of = labels[tuple(coords.T)]
    order = np.argsort(spot_of, kind="stable")
    counts = np.bincount(spot_of, minlength=n + 1)[1:]
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return coords[order].astype(np.int16), offsets


def write_spot_file(path, voxels, offsets, shape):
    """Writes one case's spots (uncompressed .npz); the file appears only once complete."""
    tmp = f"{path}.partial"
    with open(tmp, "wb") as f:
        np.savez(f, voxels=np.asarray(voxels, dtype=np.int16), offsets=np.asarray(offsets, dtype=np.int64),
                 shape=np.asarray(shape, dtype=np.int64))
    os.replace(tmp, path)


def read_spot_file(path):
    """(voxels, offsets, shape) of one case."""
    with np.load(path) as z:
        return z["voxels"], z["offsets"], tuple(int(x) for x in z["shape"])


def draw_spot_voxel(voxels, offsets):
    """One spot with equal chance, then one of its voxels with equal chance: (spot, (z, y, x)). None if no spot."""
    n_spots = len(offsets) - 1
    if n_spots < 1:
        return None
    s = np.random.randint(n_spots)
    lo, hi = int(offsets[s]), int(offsets[s + 1])
    return s, voxels[lo + np.random.randint(hi - lo)]


# ---- the training dataset ----

class nnUNetDatasetSpotFirst(nnUNetDataset):
    """nnU-Net's dataset; load_case hands back one voxel of one spot (drawn as above) as the class_locations."""

    def __init__(self, folder, case_identifiers=None, num_images_properties_loading_threshold=0,
                 folder_with_segs_from_previous_stage=None, spot_index_folder=None, foreground_label=1):
        super().__init__(folder, case_identifiers, num_images_properties_loading_threshold,
                         folder_with_segs_from_previous_stage)
        if spot_index_folder is None:
            raise ValueError("spot_index_folder is required")
        self.spot_index_folder = str(spot_index_folder)
        self.foreground_label = foreground_label
        missing = [k for k in self.dataset if not isfile(self.spot_file(k))]
        if missing:
            raise RuntimeError(f"Spot index {self.spot_index_folder}: {len(missing)} of {len(self.dataset)} cases "
                               "have no spot file; run studies/spot-first-sampling/scripts/17-build-spot-index.py")

    def spot_file(self, key):
        return join(self.spot_index_folder, f"{key}.npz")

    def draw(self, key, seg_shape):
        """(spot, voxel, spots in the case) for one forced patch; spot and voxel are None if the case has no spot."""
        voxels, offsets, shape = read_spot_file(self.spot_file(key))
        if tuple(shape) != tuple(int(x) for x in seg_shape):
            raise RuntimeError(f"Spot index {self.spot_index_folder}: a case's shape is {shape} in the index but "
                               f"{tuple(seg_shape)} in the preprocessed data; rebuild the index")
        drawn = draw_spot_voxel(voxels, offsets)
        spot, voxel = drawn if drawn is not None else (None, None)
        trace = os.environ.get(ENV_TRACE)
        if trace:
            with open(join(trace, f"{os.getpid()}.txt"), "a") as f:
                f.write(f"{-1 if spot is None else spot} {len(offsets) - 1}\n")
        return spot, voxel, len(offsets) - 1

    def load_case(self, key):
        data, seg, properties = super().load_case(key)
        spot, voxel, _ = self.draw(key, seg.shape[1:])
        if voxel is None:
            return data, seg, properties       # no spot in this case: nnU-Net's own class_locations
        properties = dict(properties)          # never change a dict nnU-Net may keep
        properties["class_locations"] = {self.foreground_label: np.array([[0, *(int(v) for v in voxel)]],
                                                                         dtype=np.int64)}
        return data, seg, properties


# ---- the trainers ----

def read_index_info(folder):
    """The contents of <folder>/spot_index.json."""
    with open(join(folder, INDEX_FILE), encoding="utf-8") as f:
        return json.load(f)


def spot_index_summary(folder, keys):
    """Counts over some cases of the index, for the training log and W&B (numbers only)."""
    info = read_index_info(folder)
    spots = np.array([info["cases"][k]["spots"] for k in keys])
    return {"cases": int(len(spots)), "spots": int(spots.sum()), "median_spots_per_case": float(np.median(spots)),
            "max_spots_per_case": int(spots.max()), "cases_with_one_spot": int((spots == 1).sum()),
            "cases_without_spot": int((spots == 0).sum())}


class _SpotFirstSampling:
    """Mixin, placed before an nnU-Net trainer: the training cases are read through nnUNetDatasetSpotFirst."""
    _spot_summary = None

    def _spot_index_folder(self):
        folder = os.environ.get(ENV_INDEX)
        if not folder:
            raise RuntimeError(f"{ENV_INDEX} is not set: the folder of the spot index "
                               "(made by studies/spot-first-sampling/scripts/17-build-spot-index.py)")
        if not isfile(join(folder, INDEX_FILE)):
            raise RuntimeError(f"{ENV_INDEX}={folder}: {INDEX_FILE} not found; run studies/spot-first-sampling/scripts/17-build-spot-index.py")
        info = read_index_info(folder)
        made_from = os.path.realpath(info["preprocessed_folder"])
        if made_from != os.path.realpath(self.preprocessed_dataset_folder):
            raise RuntimeError(f"The spot index in {folder} was made from {made_from}, but this training reads "
                               f"{os.path.realpath(self.preprocessed_dataset_folder)}")
        return folder

    def _check_spot_first_applies(self):
        if version("nnunetv2") != NNUNET_VERSION:
            raise RuntimeError(f"Spot-first sampling was checked against nnU-Net {NNUNET_VERSION}, "
                               f"not {version('nnunetv2')}")
        lm = self.label_manager
        if len(self.configuration_manager.patch_size) != 3 or self.is_cascaded:
            raise RuntimeError("Spot-first sampling is for 3D, non-cascaded configurations only")
        if lm.has_regions or lm.has_ignore_label or len(lm.foreground_labels) != 1:
            raise RuntimeError("Spot-first sampling needs exactly one foreground label, no regions, no ignore label")

    def get_tr_and_val_datasets(self):
        dataset_tr, dataset_val = super().get_tr_and_val_datasets()     # nnU-Net's split and validation dataset
        self._check_spot_first_applies()
        folder = self._spot_index_folder()
        keys = list(dataset_tr.keys())
        dataset_tr = nnUNetDatasetSpotFirst(self.preprocessed_dataset_folder, keys,
                                            num_images_properties_loading_threshold=0,
                                            folder_with_segs_from_previous_stage=self.folder_with_segs_from_previous_stage,
                                            spot_index_folder=folder,
                                            foreground_label=self.label_manager.foreground_labels[0])
        s = spot_index_summary(folder, keys)
        self._spot_summary = s
        self.print_to_log_file(
            f"Spot-first sampling: the forced patch of each batch is centred on a random voxel of one bleed spot, "
            f"each spot of the case with an equal chance (26-connected components; index {folder}). Training "
            f"cases: {s['cases']}, spots: {s['spots']} (median {s['median_spots_per_case']:g} per case, at most "
            f"{s['max_spots_per_case']}); {s['cases_with_one_spot']} cases with one spot; "
            f"{s['cases_without_spot']} cases without a spot keep nnU-Net's own rule. Validation cases: "
            f"{len(dataset_val)}, nnU-Net's own loader and data.")
        return dataset_tr, dataset_val

    def on_train_start(self):
        super().on_train_start()
        run = getattr(self, "_wandb_run", None)
        if run is not None and self._spot_summary is not None:
            try:
                run.config.update({"patch_sampling": "spot-first",
                                   **{f"spot_index_{k}": v for k, v in self._spot_summary.items()}},
                                  allow_val_change=True)
            except Exception as e:       # W&B must never stop the training
                self.print_to_log_file(f"W&B: spot-first settings not logged ({type(e).__name__}: {e})")


class nnUNetTrainer_250epochs_WandB_SpotFirst(_SpotFirstSampling, _wandb_trainers.nnUNetTrainer_250epochs_WandB):
    """The study's trainer (nnUNetTrainer_250epochs plus W&B logging) with spot-first sampling of the forced patch."""


class nnUNetTrainer_1epoch_WandB_SpotFirst(_SpotFirstSampling, _wandb_trainers.nnUNetTrainer_1epoch_WandB):
    """For the synthetic smoke test only: 1 epoch, W&B logging, spot-first sampling."""
