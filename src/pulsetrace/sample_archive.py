"""Incremental local archives of sampled colors/geometry, never camera images."""
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np

from .patches import PATCHES
from .regions import REGIONS
from .sampling import Sample


def encode_number(value):
    value = float(value)
    if np.isnan(value):
        return None
    if np.isposinf(value):
        return 'Infinity'
    if np.isneginf(value):
        return '-Infinity'
    return value


def decode_number(value):
    if value is None:
        return np.nan
    if value in ('Infinity', '-Infinity'):
        return float(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError('Invalid archived numeric value')
    return float(value)


def sample_record(sample):
    result = dict(type='sample', time_s=encode_number(sample.time), reset_reason=sample.reset_reason)
    for field in ('rgb', 'geometry', 'patch_rgb'):
        result[field] = {n:[encode_number(v) for v in values] for n,values in getattr(sample, field).items()}
    for field in ('pixels', 'patch_pixels'):
        result[field] = {n:encode_number(v) for n,v in getattr(sample, field).items()}
    if sample.background is not None:
        bg=sample.background
        result['background']=dict(status=bg['status'],reason=bg['reason'],
            rgb=[encode_number(v) for v in bg['rgb']],pixels=bg['pixels'],bounds=bg['bounds'])
    if sample.face_skin is not None:
        skin=sample.face_skin
        result['face_skin']=dict(status=skin['status'],reason=skin['reason'],pixels=skin['pixels'],
                               rgb=[encode_number(v) for v in skin['rgb']])
    if sample.contour_rgb is not None:
        result["contour_rgb"] = [[encode_number(channel) for channel in region] for region in sample.contour_rgb]
    return result


def record_sample(record):
    if not isinstance(record, dict) or record.get('type') != 'sample':
        raise ValueError('Expected an archived sample')
    t = decode_number(record.get('time_s'))
    if not np.isfinite(t):
        raise ValueError('Archived timestamp must be finite')
    fields = {}
    for field, names, width in (('rgb', REGIONS, 3), ('geometry', REGIONS, 5), ('patch_rgb', PATCHES, 3),
                                ('pixels', REGIONS, None), ('patch_pixels', PATCHES, None)):
        raw = record.get(field)
        if not isinstance(raw, dict) or set(raw) != set(names):
            raise ValueError('Missing or unknown archived '+field+' regions')
        fields[field] = {}
        for name,value in raw.items():
            if width is not None:
                if not isinstance(value, list) or len(value) != width:
                    raise ValueError('Invalid archived '+field+' shape')
                fields[field][name] = np.array([decode_number(v) for v in value])
            else:
                number = decode_number(value)
                if not np.isfinite(number) or number < 0:
                    raise ValueError('Invalid archived sampled area')
                fields[field][name] = number
    reason = record.get('reset_reason')
    if reason is not None and not isinstance(reason, str):
        raise ValueError('Invalid archived reset reason')
    background=None
    if 'background' in record:
        bg=record['background']
        if not isinstance(bg,dict) or bg.get('status') not in ('available','unavailable'):
            raise ValueError('Invalid background status')
        raw=bg.get('rgb');bounds=bg.get('bounds');pixels=bg.get('pixels')
        if (not isinstance(raw,list) or len(raw)!=3 or not isinstance(bounds,list) or len(bounds)!=4 or
            any(isinstance(v,bool) or not isinstance(v,int) or v<0 for v in bounds) or
            bounds[2]<=bounds[0] or bounds[3]<=bounds[1] or isinstance(pixels,bool) or
            not isinstance(pixels,int) or pixels<0):
            raise ValueError('Invalid background measurements')
        rgb=np.array([decode_number(v) for v in raw])
        if bg['status']=='available':
            if (bg.get('reason') is not None or not np.isfinite(rgb).all() or (rgb<0).any() or
                pixels!=(bounds[2]-bounds[0])*(bounds[3]-bounds[1])):
                raise ValueError('Invalid available background')
        elif pixels!=0 or not np.isnan(rgb).all() or bg.get('reason') not in (
                'face_not_tracked','invalid_face_geometry','face_overlaps_background','insufficient_pixels'):
            raise ValueError('Invalid unavailable background')
        background=dict(status=bg['status'],reason=bg.get('reason'),rgb=rgb,pixels=pixels,bounds=bounds)
    face_skin=None
    if 'face_skin' in record:
        skin=record['face_skin']
        if (not isinstance(skin,dict) or skin.get('status') not in ('available','unavailable') or
            not isinstance(skin.get('rgb'),list) or len(skin['rgb'])!=3 or
            isinstance(skin.get('pixels'),bool) or not isinstance(skin.get('pixels'),int)):
            raise ValueError('Invalid face-skin measurements')
        rgb=np.array([decode_number(v) for v in skin['rgb']]);count=skin['pixels']
        if skin['status']=='available':
            if count<30 or not np.isfinite(rgb).all() or (rgb<=0).any() or skin.get('reason') is not None:
                raise ValueError('Invalid available face-skin measurement')
        elif count!=0 or not np.isnan(rgb).all() or skin.get('reason') not in ('face_not_tracked','invalid_face_geometry','invalid_rgb'):
            raise ValueError('Invalid unavailable face-skin measurement')
        face_skin=dict(status=skin['status'],reason=skin.get('reason'),rgb=rgb,pixels=count)
    contour_rgb = None
    if 'contour_rgb' in record:
        raw = record['contour_rgb']
        if (not isinstance(raw, list) or len(raw) != len(REGIONS)
                or any(not isinstance(region, list) or len(region) != 3 for region in raw)):
            raise ValueError('Invalid contour RGB shape')
        contour_rgb = np.array([[decode_number(channel) for channel in region] for region in raw])
        valid = np.isfinite(contour_rgb) & (contour_rgb >= 0) & (contour_rgb <= 255)
        if not np.all(valid.all(axis=1) | np.isnan(contour_rgb).all(axis=1)):
            raise ValueError('Invalid contour RGB measurement')
    return Sample(t, **fields, reset_reason=reason, background=background,
                  face_skin=face_skin, contour_rgb=contour_rgb)


def provenance():
    root = Path(__file__).parent
    return dict(versions={n:importlib.metadata.version(n) for n in ('pulsetrace','numpy','scipy','opencv-contrib-python')},
        source_sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in
                       ('signal.py','regional_quality.py','streaming.py','sampling.py','agreement.py',
                        'capture.py','tracking.py','background.py','lighting.py','face_skin.py','recovery.py','live_stability.py','subpixel.py',
                        'camera_controls.py','scan_preparation.py','display_hold.py','face_sampling.py','skin_screening.py','capture_guidance.py','contour_fallback.py')})


def validate_face_skin_config(metadata):
    config=metadata.get('face_skin_diagnostic')
    if config and (not isinstance(config,dict) or config.get('method')!='pos' or config.get('mask_version')!=1):
        raise ValueError('Invalid face-skin diagnostic configuration')


class SampleWriter:
    def __init__(self, path, metadata):
        self.path, self.metadata, self.count = Path(path), metadata, 0

    def __enter__(self):
        validate_face_skin_config(self.metadata)
        if self.metadata.get('background_reference'):
            from .background import validate_roi
            config=self.metadata['background_reference']
            if not isinstance(config,dict) or 'roi' not in config:
                raise ValueError('Missing background ROI configuration')
            validate_roi(config['roi'])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open('w')
        try:
            header = dict(type='sample_session', schema_version=4 if self.metadata.get('contour_fallback') else 3 if self.metadata.get('face_skin_diagnostic') else 2 if self.metadata.get('background_reference') else 1, metadata=self.metadata,
                provenance=provenance(), frames_saved=False,
                values='RGB means, sampled areas and geometry only; null=NaN; Infinity strings preserve infinities',
                scope='Samples consumed by the engine; camera queue drops are represented by timestamp gaps')
            self.file.write(json.dumps(header, allow_nan=False)+'\n')
            self.file.flush()
        except Exception:
            self.file.close()
            raise
        return self

    def write(self, sample):
        if (sample.contour_rgb is not None) != bool(self.metadata.get('contour_fallback')):
            raise ValueError('Contour measurements must match archive configuration')
        if (sample.face_skin is not None)!=bool(self.metadata.get('face_skin_diagnostic')):
            raise ValueError('Face-skin measurements must match archive configuration')
        if (sample.background is not None) != bool(self.metadata.get('background_reference')):
            raise ValueError('Background measurements must match the archive configuration')
        self.file.write(json.dumps(sample_record(sample), allow_nan=False)+'\n')
        self.file.flush()
        self.count += 1

    def __exit__(self, *args):
        self.file.close()


class SampleReader:
    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        self.file = self.path.open()
        try:
            self.header = json.loads(self.file.readline())
            if (not isinstance(self.header, dict) or self.header.get('type') != 'sample_session'
                    or self.header.get('schema_version') not in (1,2,3,4) or not isinstance(self.header.get('metadata'), dict)):
                raise ValueError('Unsupported sample archive header')
            version=self.header['schema_version'];meta=self.header['metadata']
            validate_face_skin_config(meta)
            if (version>=3)!=bool(meta.get('face_skin_diagnostic')):
                raise ValueError('Face-skin configuration does not match archive schema')
            if (version == 4) != bool(meta.get('contour_fallback')):
                raise ValueError('Contour configuration does not match archive schema')
            if version<3 and (version==2) != bool(meta.get('background_reference')):
                raise ValueError('Background configuration does not match archive schema')
            if self.header['metadata'].get('background_reference'):
                from .background import validate_roi
                config=self.header['metadata']['background_reference']
                if not isinstance(config,dict) or 'roi' not in config:
                    raise ValueError('Missing background ROI configuration')
                validate_roi(config['roi'])
        except Exception:
            self.file.close()
            raise
        return self

    def __iter__(self):
        for line_number,line in enumerate(self.file, 2):
            try:
                record=json.loads(line)
                if ('background' in record) != bool(self.header['metadata'].get('background_reference')):
                    raise ValueError('Background fields do not match archive schema')
                if ('face_skin' in record)!=(self.header['schema_version']>=3):
                    raise ValueError('Face-skin fields do not match archive schema')
                if ('contour_rgb' in record) != (self.header['schema_version'] == 4):
                    raise ValueError('Contour fields do not match archive schema')
                yield record_sample(record)
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f'Invalid sample archive at line {line_number}: {exc}') from exc

    def __exit__(self, *args):
        self.file.close()
