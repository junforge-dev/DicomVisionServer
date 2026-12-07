"""Scan-time evidence for description-based CT phase association."""
import re

from pydicom.dataset import Dataset

from app.models.viewer import GatedCTSource, InstanceRecord


GATED_DESCRIPTION = re.compile(
    r"(?P<acquisition>.+?)(?:\^I(?P<index>[0-9]+))?,\s*Gated,\s*"
    r"(?P<percent>[+-]?[0-9]+(?:\.[0-9]+)?)\s*%\s*(?P<suffix>[A-Z]?)",
    re.IGNORECASE | re.ASCII,
)

def source_from_header(ds: Dataset) -> GatedCTSource | None:
    # A slice can lack SeriesDescription even when its parent is a Gated series.
    if getattr(ds, "Modality", None) != "CT":
        return None
    kernel = getattr(ds, "ConvolutionKernel", None) or ()
    if isinstance(kernel, str):
        kernel = (kernel,)
    kernels = tuple(str(k).strip().upper() for k in kernel if str(k).strip())
    uid = str(getattr(ds, "AcquisitionUID", "") or "").strip() or None
    algorithm = str(getattr(ds, "ReconstructionAlgorithm", "") or "").strip().upper() or None
    return GatedCTSource(uid, kernels, algorithm) if uid or kernels or algorithm else None


def source_signature(instances: list[InstanceRecord]) -> tuple | None:
    """Missing fields are not contradictions, but an unlabelled series cannot bridge signatures."""
    uids, kernels, algorithms = set(), set(), set()
    for instance in instances:
        source = instance.gated_ct_source
        if source is None:
            continue
        if source.acquisition_uid:
            uids.add(source.acquisition_uid)
        if source.convolution_kernel:
            kernels.add(source.convolution_kernel)
        if source.reconstruction_algorithm:
            algorithms.add(source.reconstruction_algorithm)
    if any(len(values) > 1 for values in (uids, kernels, algorithms)):
        return None
    return next(iter(uids), None), next(iter(kernels), ()), next(iter(algorithms), None)
