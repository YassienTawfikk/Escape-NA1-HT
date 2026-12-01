"""Shared loading and drawing for the qualitative figures (office PC; reads only).

Images: nnU-Net inputs (04 - nnU-Net Inputs/nnUNet_raw/Dataset801_HTMixed/imagesTr), the same grid as the
reference masks (labelsTr) and the out-of-fold predictions. Display:
  CT : back to Hounsfield units with the export's own standardisation (HU = value x SD + mean, Export Log.csv);
       exact inside the export clip of -20 to 120 HU. Window level 40 HU, width 80 HU (0 to 80 HU).
  MRI: the export's standardised units (z-score over head soft tissue, clipped at the 99.5th percentile inside the
       head); fixed window -2.5 to +2.5. Blood stays dark on GRE/SWI.
Orientation: radiological (patient's left on the image right), anterior up; physical pixel aspect kept.
Masks are never interpolated: fills use nearest-neighbour display and outlines follow voxel edges."""
import os
import numpy as np
import pandas as pd
import nibabel as nib
from importlib import util

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "ESCAPE-NA1 HT PROJECT"))
RAW = f"{P}/04 - nnU-Net Inputs/nnUNet_raw/Dataset801_HTMixed"
RES = f"{P}/05 - Results"
LOCAL = f"{P}/06 - Notebooks/Qualitative Figure Candidates"
RUN = {"N": "Mixed", "R": "Mixed-ResEncL"}
CT_WINDOW = (0.0, 80.0)          # HU (level 40, width 80)
MRI_WINDOW = (-2.5, 2.5)         # standardised units
_spec = util.spec_from_file_location("scan_slice_errors", os.path.join(HERE, "scan_slice_errors.py"))
SSE = util.module_from_spec(_spec); _spec.loader.exec_module(SSE)

_log = pd.read_csv(f"{P}/04 - nnU-Net Inputs/Export Log.csv").set_index("Case ID")
_rounds = pd.read_csv(f"{RES}/Per-Patient Metrics.csv")
_rounds = _rounds[_rounds.Run == "Mixed"].set_index("Case ID")["Round"]


def _las(img):
    x = np.asanyarray(img.dataobj)
    codes = nib.aff2axcodes(img.affine)
    if codes[:2] != ("R", "A"):
        raise ValueError(f"unexpected orientation {codes}")
    return x[::-1]                                   # first axis now runs right-to-left of the patient


def load_case(c, models=("N", "R")):
    """Returns dict: img (display units), gt (bool), pred[k] (bool), cat[k] (uint8 categories, 3D, from
    scan_slice_errors.categorise), zoom (x, y, z mm), modality, window."""
    im_nii = nib.load(f"{RAW}/imagesTr/{c}_0000.nii.gz"); lab = nib.load(f"{RAW}/labelsTr/{c}.nii.gz")
    if im_nii.shape != lab.shape or not np.allclose(im_nii.affine, lab.affine, atol=1e-3):
        raise ValueError("image and mask grids differ")
    mod = _log.loc[c, "Modality"]
    img = _las(im_nii).astype(np.float32)
    if mod == "CT":
        img = img * float(_log.loc[c, "SD Inside Head"]) + float(_log.loc[c, "Mean Inside Head"])
    gt = _las(lab) > 0
    out = {"img": img, "gt": gt, "pred": {}, "cat": {}, "zoom": tuple(float(v) for v in lab.header.get_zooms()[:3]),
           "modality": mod, "window": CT_WINDOW if mod == "CT" else MRI_WINDOW}
    rnd = int(_rounds.loc[c])
    for k in models:
        pn = nib.load(f"{RES}/Predictions/{RUN[k]}/round_{rnd}/{c}.nii.gz")
        if pn.shape != lab.shape or not np.allclose(pn.affine, lab.affine, atol=1e-3):
            raise ValueError(f"prediction grid differs ({k})")
        p = _las(pn) > 0
        m, _, _ = SSE.categorise(gt, p)              # 3D, 26-connected, same rules as steps 9 and 33
        out["pred"][k] = p; out["cat"][k] = m
    return out


def slice2d(vol, z):
    """Axial slice for imshow(origin='lower'): rows = posterior->anterior, columns = patient right->left."""
    return vol[:, :, z].T


def outline_segments(mask):
    """Voxel-edge outline of a 2D boolean mask (as shown with origin='lower'), as line segments in pixel coords."""
    m = np.pad(mask, 1)
    segs = []
    dv = m[:, 1:] != m[:, :-1]                       # vertical edges between columns
    for r, c in zip(*np.where(dv)):
        segs.append([(c - 0.5, r - 1 - 0.5), (c - 0.5, r - 1 + 0.5)])
    dh = m[1:, :] != m[:-1, :]                       # horizontal edges between rows
    for r, c in zip(*np.where(dh)):
        segs.append([(c - 1 - 0.5, r - 0.5), (c - 1 + 0.5, r - 0.5)])
    return segs


def crop_box(focus, keep, zoom, fov_mm=80.0, margin_mm=8.0, max_mm=140.0):
    """Square window (x0, x1, y0, y1) in pixel coords: centred on the focus mask, at least fov_mm wide, widened to
    keep the 'keep' mask (plus margin) when possible, never wider than max_mm."""
    px = zoom[0]
    ys, xs = np.where(focus if focus.any() else keep)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    side = fov_mm / px
    ky, kx = np.where(keep)
    if len(ky):
        need = 2 * max(abs(ky - cy).max(), abs(kx - cx).max()) + 2 * margin_mm / px
        side = min(max(side, need), max_mm / px)
    return cx - side / 2, cx + side / 2, cy - side / 2, cy + side / 2
