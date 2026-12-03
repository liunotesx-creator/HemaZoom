"""HemaZoom input: three 96 mm planes around the largest baseline hematoma component.

The CT and mask are reoriented to LPS axis order (acquisition obliquity is kept).
On the native mask, the largest 3D connected component (face connectivity) defines the axial slice with
the largest component area. Three planes are sampled along the scan (slice) axis at
+5, 0 and -5 mm from that slice, on a 0.5 mm in-plane grid, centred on the in-plane
bounding box of the component over the three planes. Each 96 mm plane is windowed
with three HU windows and resized to 224 x 224.
"""
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt, label
from skimage.transform import resize

# Output z spacing of the single-slice resampling grid; it does not affect a one-slice sample.
_SLICE_SPACING_MM = 5.0


def read_pair(image_path, mask_path):
    image = sitk.ReadImage(str(image_path))
    mask = sitk.ReadImage(str(mask_path))
    if image.GetDimension() != 3 or mask.GetDimension() != 3:
        raise ValueError('CT and mask must be 3D images')
    if image.GetSize() != mask.GetSize():
        raise ValueError('CT and mask sizes differ')
    for attr in ('GetOrigin', 'GetSpacing', 'GetDirection'):
        if not np.allclose(getattr(image, attr)(), getattr(mask, attr)(), atol=1e-4, rtol=1e-5):
            raise ValueError(f'CT and mask geometry differ ({attr[3:].lower()})')
    if not (sitk.GetArrayViewFromImage(mask) > 0).any():
        raise ValueError('empty hematoma mask')
    return image, mask


def mask_volume_ml(mask):
    voxels = int((sitk.GetArrayViewFromImage(mask) > 0).sum())
    return voxels * float(np.prod(mask.GetSpacing())) / 1000


def flip_rows(image):
    """Reverse the row (y) axis of the pixel array while keeping the header geometry."""
    array = sitk.GetArrayFromImage(image)[:, ::-1, :].copy()
    out = sitk.GetImageFromArray(array)
    out.CopyInformation(image)
    return out


def largest_component_anchor(mask, offsets_mm):
    """Return (cx, cy, peak_z) in voxel indices of the oriented mask."""
    occupied = sitk.GetArrayFromImage(mask) > 0
    components, _ = label(occupied)
    counts = np.bincount(components.ravel())
    counts[0] = 0
    component = components == int(counts.argmax())
    peak = int(component.sum((1, 2)).argmax())
    dz = mask.GetSpacing()[2]
    planes = [int(np.clip(np.rint(peak + d / dz), 0, occupied.shape[0] - 1)) for d in offsets_mm]
    yy, xx = np.where(component[planes].any(0))
    return float((xx.min() + xx.max()) / 2), float((yy.min() + yy.max()) / 2), peak


def _resize(plane, size):
    return resize(plane, (size, size), order=1, preserve_range=True, anti_aliasing=True).astype(np.float32)


def _lesion_occupancy(mask_plane, spacing_mm, rim_mm, crop, size):
    """Resized hematoma occupancy of the centre plane, used only for CAM localisation."""
    inside = distance_transform_edt(np.pad(mask_plane, 1), sampling=spacing_mm)[1:-1, 1:-1]
    parts = [mask_plane & (inside > rim_mm), mask_plane & (inside <= rim_mm)]
    parts = [_resize(p.astype(np.float32)[crop, crop], size).astype(np.float16).astype(np.float32) for p in parts]
    return (parts[0] + parts[1]).astype(np.float16)


def sample_planes(image, mask, anchor, cfg):
    """Sample the three windowed planes (3 planes x 3 windows x size x size, float16)."""
    cx, cy, peak = anchor
    res = cfg['in_plane_spacing_mm']
    fov, margin, size = cfg['field_of_view_px'], cfg['sampling_margin_px'], cfg['output_size']
    centre_index = list(cfg['plane_offsets_mm']).index(0.0)
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    spacing = np.asarray(image.GetSpacing())
    x0 = int(round(cx * spacing[0] / res - (fov - 1) / 2))
    y0 = int(round(cy * spacing[1] / res - (fov - 1) / 2))
    z_max = (image.GetSize()[2] - 1) * spacing[2]
    crop = slice(margin, margin + fov)
    mask_outside = bool(cfg.get('mask_outside_hematoma', False))
    planes, lesion = [], None
    for k, offset in enumerate(cfg['plane_offsets_mm']):
        z_mm = float(np.clip(peak * spacing[2] + offset, 0, z_max))
        origin = np.asarray(image.GetOrigin()) + direction @ np.array([(x0 - margin) * res, (y0 - margin) * res, z_mm])
        sampler = sitk.ResampleImageFilter()
        sampler.SetSize([fov + 2 * margin, fov + 2 * margin, 1])
        sampler.SetOutputSpacing([res, res, _SLICE_SPACING_MM])
        sampler.SetOutputDirection(image.GetDirection())
        sampler.SetOutputOrigin(tuple(origin))
        sampler.SetInterpolator(sitk.sitkLinear)
        sampler.SetDefaultPixelValue(-1024)
        sampler.SetOutputPixelType(sitk.sitkFloat32)
        ct = sampler.Execute(image)
        hu = sitk.GetArrayFromImage(ct)[0][crop, crop]
        windows = [(np.clip(hu, lo, hi) - lo) / (hi - lo) for lo, hi in cfg['windows_hu']]
        plane = np.stack([_resize(w, size) for w in windows])
        if k == centre_index or mask_outside:
            seg = sitk.Resample(mask, ct, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
            plane_mask = sitk.GetArrayFromImage(seg)[0] > 0
            if mask_outside:
                # Replicate hematoma-only masking: nearest-neighbour binary mask on each plane; background = 0 (window lower bound).
                cropped_mask = plane_mask[crop, crop].astype(np.uint8)
                resized_mask = resize(cropped_mask, (size, size), order=0, preserve_range=True, anti_aliasing=False) > 0
                plane = plane * resized_mask[None, :, :]
            if k == centre_index:
                lesion = _lesion_occupancy(plane_mask, [res, res], cfg['lesion_rim_mm'], crop, size)
        planes.append(plane)
    x = np.asarray(planes, dtype=np.float16)
    if not (np.isfinite(x).all() and 0 <= x.min() <= x.max() <= 1):
        raise RuntimeError('sampled planes out of range')
    return x, lesion


def prepare_case(image_path, mask_path, cfg, flip=False):
    """Return {'image', 'lesion', 'volume_ml'} for one patient."""
    raw_image, raw_mask = read_pair(image_path, mask_path)
    volume_ml = mask_volume_ml(raw_mask)
    image = sitk.DICOMOrient(raw_image, cfg['orientation'])
    mask = sitk.DICOMOrient(sitk.Cast(raw_mask > 0, sitk.sitkUInt8), cfg['orientation'])
    if flip:
        image, mask = flip_rows(image), flip_rows(mask)
    anchor = largest_component_anchor(mask, cfg['plane_offsets_mm'])
    x, lesion = sample_planes(image, mask, anchor, cfg)
    return {'image': x, 'lesion': lesion, 'volume_ml': volume_ml}
