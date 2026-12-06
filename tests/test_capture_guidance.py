from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from pulsetrace.capture_guidance import CaptureGuidance
from test_streaming import samples


def sample():
    s=next(samples())
    for v in s.geometry.values():v[4]=100
    return s


@pytest.mark.parametrize('brightness',[40.,100.,200.])
def test_even_lighting_does_not_depend_on_absolute_skin_brightness(brightness):
    s=sample()
    for rgb in s.rgb.values():rgb[:]=brightness
    original=deepcopy(s)
    assert CaptureGuidance().update(s)['reason'] is None
    for n in s.rgb:np.testing.assert_array_equal(s.rgb[n],original.rgb[n])


def test_one_sided_light_has_an_explanation_without_changing_pulse_inputs():
    s=sample();s.rgb['left_cheek'][:]=160;s.rgb['right_cheek'][:]=70
    hint=CaptureGuidance().update(s)
    assert hint['reason']=='uneven_light' and hint['cheek_brightness_ratio']==pytest.approx(70/160)
    np.testing.assert_array_equal(s.rgb['right_cheek'],70)


def test_motion_notice_has_bounded_duration_and_face_loss_clears_it():
    s=sample();guide=CaptureGuidance();s.geometry['forehead'][2]=.06
    assert guide.update(s)['reason']=='motion'
    s.geometry['forehead'][2]=0
    assert guide.update(replace(s,time=.5))['reason']=='motion'
    assert guide.update(replace(s,time=1.1))['reason'] is None
    s.geometry['forehead'][2]=.06;guide.update(replace(s,time=2))
    missing=deepcopy(s)
    for n in missing.rgb:missing.rgb[n][:]=np.nan;missing.pixels[n]=0
    assert guide.update(replace(missing,time=2.1))['reason']=='face_not_tracked'
    s.geometry['forehead'][2]=0
    assert guide.update(replace(s,time=2.2))['reason'] is None


def test_small_face_guidance_uses_geometry_not_expected_heart_rate():
    s=sample()
    for value in s.geometry.values():value[4]=45
    assert CaptureGuidance().update(s)['reason']=='small_face'
