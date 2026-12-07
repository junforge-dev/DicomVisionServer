"""Source-locked Tukey integration for point-source MTF (array coordinates: row, column)."""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class WeightedSource:
    signal: np.ndarray
    peak: tuple[int, int]
    noise: float
    amplitude: float
    polarity: int
    expanded: bool
    neighbor: bool
    taper_signal: bool
    support_yx: tuple[float, float]
    context_shape: tuple[int, int]
    comparisons: tuple[tuple[str, tuple[np.ndarray, np.ndarray] | None], ...] = ()


class _NeedsBackground(Exception):
    def __init__(self, radii):
        self.radii = radii


def _residual(pixels, coords, mask, base, floor):
    design = np.column_stack((np.ones(mask.sum()), *(c[mask] for c in coords)))
    values = pixels[mask]
    offset = np.median(values)
    values = values-offset
    weights = base
    for _ in range(5):
        try:
            coef = np.linalg.solve(design.T @ (weights[:, None]*design), design.T @ (weights*values))
        except np.linalg.LinAlgError as exc:
            raise ValueError("Insufficient independent background samples for MTF.") from exc
        residual = values-design@coef
        noise = 1.4826*np.median(abs(residual-np.median(residual)))
        weights = base*np.minimum(1., 1.5*max(floor, noise)/np.maximum(floor, abs(residual)))
    plane = offset + coef[0] + coords[0]*coef[1] + coords[1]*coef[2]
    return pixels-plane, float(noise)


def _core_widths(signal, peak):
    widths = []
    half = signal[peak]*.5
    if half <= 0:
        raise ValueError("The selected MTF source has no positive peak.")
    for line, center in ((signal[:,peak[1]],peak[0]), (signal[peak[0],:],peak[1])):
        crossings = []
        for side in (line[:center+1][::-1], line[center:]):
            hits = np.flatnonzero(side<=half)
            if not hits.size:
                raise ValueError("MTF source half-height crossing is outside the selected ROI.")
            i = hits[0]
            crossings.append(i-1+(side[i-1]-half)/(side[i-1]-side[i]))
        widths.append(sum(crossings))
    return np.array(widths)


def _window(norm, scale):
    def taper(coord):
        return .5*(1+np.cos(np.pi*np.clip(abs(coord)/scale-3,0,1)))
    return taper(norm[0])*taper(norm[1])


def _tail_axes(signal, norm, peak, noise, floor, extent):
    """Test signed taper-to-background contrast and connectivity, independently per axis."""
    radius = np.maximum(abs(norm[0]),abs(norm[1]))
    mass = abs((signal*_window(norm,1.)).sum())
    clip = max(6*noise,.01*peak,floor)
    def mean(samples):
        mid = np.median(samples)
        return np.clip(samples,mid-clip,mid+clip).mean()
    def trail(region, distance):
        a = signal[region & (distance>3) & (distance<4)]
        b = signal[region & (distance>=4) & (distance<extent)]
        if min(a.size,b.size)<3:
            return 0,False
        delta = mean(a)-mean(b)
        if abs(delta)<=max(floor,.001*mass/(a.size+b.size),3*noise*math.sqrt(1/a.size+1/b.size)):
            return 0,False
        sign = np.sign(delta)
        for start in (2.,2.5,3.,3.5):
            band = signal[region & (distance>=start) & (distance<start+.5)]
            if band.size<3 or sign*mean(band)<=max(floor,.001*mass/(4*band.size),3*noise/math.sqrt(band.size)):
                return sign,False
        return sign,True
    grow = []
    for along,across in (norm,norm[::-1]):
        edge = abs(along)>=abs(across)
        sectors = [trail(edge & a & b,radius) for a in (along>=0,along<0) for b in (across>=0,across<0)]
        sides = [trail(abs(across)<=1,sign*along) for sign in (-1,1)]
        grow.append(any(connected for _,connected in sectors+sides) or
                    any(a[0]*b[0]>0 for a,b in ((sectors[0],sectors[3]),(sectors[1],sectors[2]),tuple(sides))))
    return np.array(grow)


def _source_fit(pixels, peak, initial, coords, floor, extent):
    base_widths = _core_widths(initial,peak)
    available = np.minimum(peak,np.array(pixels.shape)-1-peak)
    scale = np.ones(2)
    for _ in range(8):
        widths = base_widths.copy()
        for _ in range(30):
            support = widths*scale
            if np.any(available<extent*support):
                raise _NeedsBackground(np.ceil(extent*support).astype(int)+1)
            norm = [c/w for c,w in zip(coords,support)]
            radius = np.maximum(abs(norm[0]),abs(norm[1]))
            ring = (radius>4)&(radius<extent)
            if ring.sum()<12:
                raise ValueError("Incomplete MTF background annulus.")
            weights = np.sin(np.pi*(radius[ring]-4)/(extent-4))**2
            signal,noise = _residual(pixels,norm,ring,weights,floor)
            refined = _core_widths(signal,peak)
            if np.max(abs(refined/widths-1))<1e-6:
                break
            widths = (widths+refined)/2
        else:
            break
        amplitude = float(signal[peak])
        grow = _tail_axes(signal,norm,amplitude,noise,max(abs(amplitude)*1e-6,np.finfo(float).eps),extent)
        if not grow.any():
            return signal,noise,norm,refined,support
        scale[grow] *= 1.5
    raise ValueError("MTF adaptive integration support did not converge.")


def _patch(signal, window):
    y,x=np.nonzero(window)
    rect=np.s_[max(0,y.min()-1):y.max()+2,max(0,x.min()-1):x.max()+2]
    return signal[rect]*window[rect]


def _integrate(pixels, peak, initial, coords, floor, check_stability):
    signal,noise,norm,refined,support=_source_fit(pixels,peak,initial,coords,floor,6.)
    window=_window(norm,1.1)
    amplitude=float(signal[peak])
    distant=(abs(coords[0])>2*refined[0]) | (abs(coords[1])>2*refined[1])
    neighbor=np.any(distant & (signal*window>max(.25*amplitude,5*noise)))
    taper=np.any((window>0)&(window<1)&(abs(signal)>max(.05*amplitude,5*noise)))
    comparisons=[]
    if check_stability:
        for name,scale in (("window90",.9),("window100",1.),("background55",1.1)):
            try:
                # Refit only the diagnostic background; never enlarge or relocate the baseline.
                variant,axes=signal,norm
                if name=="background55":
                    variant,_,axes,_,_=_source_fit(pixels,peak,initial,coords,floor,5.5)
                patch=_patch(variant,_window(axes,scale))
                comparisons.append((name,(patch.sum(axis=0),patch.sum(axis=1))))
            except (_NeedsBackground,ValueError):
                comparisons.append((name,None))
    return _patch(signal,window),noise,amplitude,bool(neighbor),bool(taper),tuple(support),tuple(comparisons)


def weighted_source(roi, bounds, context, *, check_stability=False):
    pixels = roi
    fixed = None
    original = None
    polarity = 1
    for _ in range(9):
        if pixels.size > 1_048_576:
            raise ValueError("Weighted MTF background exceeds the supported sampling grid.")
        if not np.isfinite(pixels).all():
            raise ValueError("MTF background contains non-finite pixels.")
        yy,xx = np.indices(pixels.shape)
        border = np.ones(pixels.shape,dtype=bool)
        band = max(1,math.ceil(min(pixels.shape)*.1))
        border[band:-band,band:-band] = False
        floor = max(np.ptp(pixels)*1e-12,np.finfo(float).eps)
        initial,_ = _residual(pixels,((yy-yy.mean())/pixels.shape[0],(xx-xx.mean())/pixels.shape[1]),
                              border,np.ones(border.sum()),floor)
        if fixed is None:
            if np.max(abs(initial)) <= floor:
                raise ValueError("No detectable point-source signal above the background plane.")
            polarity = -1 if -initial.min()>initial.max() else 1
            peak = tuple(np.unravel_index((polarity*initial).argmax(),pixels.shape))
            if bounds and not (bounds[0]<=peak[1]<=bounds[2] and bounds[1]<=peak[0]<=bounds[3]):
                raise ValueError("The detected point source is outside the selected ROI.")
            original = peak
        else:
            peak = fixed
        if any(p<2 or p>n-3 for p,n in zip(peak,pixels.shape)):
            raise ValueError("The selected MTF ROI does not surround the source.")
        try:
            signal,noise,amplitude,neighbor,taper,support,comparisons = _integrate(polarity*pixels,peak,polarity*initial,
                                                              (yy-peak[0],xx-peak[1]),floor,check_stability)
            if signal.sum()<=max(np.finfo(float).tiny,abs(signal).sum()*1e-12):
                raise ValueError("MTF ROI produced an invalid zero-frequency response")
            return WeightedSource(signal,original,noise,amplitude,polarity,fixed is not None,neighbor,taper,support,pixels.shape,comparisons)
        except _NeedsBackground as exc:
            if context is None:
                raise ValueError("Insufficient real background around the selected MTF source.") from exc
            image,top,left = context
            center = np.array(original)+(top,left)
            radii = exc.radii if fixed is None else np.maximum(fixed,exc.radii)
            low,high = center-radii,center+radii+1
            if np.any(low<0) or np.any(high>image.shape):
                raise ValueError("Insufficient real background inside the source image.") from exc
            pixels = np.asarray(image[low[0]:high[0],low[1]:high[1]],dtype=np.float64)
            fixed = tuple(radii)
    raise ValueError("MTF adaptive integration support did not converge.")
