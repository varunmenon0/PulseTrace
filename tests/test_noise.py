import numpy as np
import pytest

from pulsetrace.noise import prepare_noise_test,screen_noise
from pulsetrace.validity import guarded_estimate
from test_validity import image_fixture


@pytest.mark.parametrize('bpm',[48,90,120,180])
def test_fixed_projection_retains_broad_clean_periodicity(bpm):
    t=np.arange(360)/30
    rgb=np.array([120.,110.,90.])+np.sin(2*np.pi*bpm/60*t[:,None])*[.6,3.,.2]
    original=rgb.copy();test=prepare_noise_test(t,rgb)
    assert screen_noise(bpm,test)['p_value']==.01
    assert screen_noise(bpm,test)['bpm']==bpm
    np.testing.assert_array_equal(rgb,original)
    np.testing.assert_array_equal(test['null_maxima'],prepare_noise_test(t,rgb)['null_maxima'])


def test_flat_signal_counts_null_ties_conservatively_and_never_invents_candidate():
    t=np.arange(360)/30;test=prepare_noise_test(t,np.tile([120,110,90],(360,1)))
    assert screen_noise(90,test)['p_value']==1
    assert screen_noise(90,test)['bpm'] is None
    assert screen_noise(None,None)['bpm'] is None
    with pytest.raises(ValueError):screen_noise(39,test)
    with pytest.raises(ValueError):prepare_noise_test(t[::2],np.ones((180,3)))


def test_opt_in_screen_preserves_old_candidate_and_default_result():
    t,frames,rgb,bg=image_fixture()
    default=guarded_estimate(t,frames,rgb,bg,quality_eligible=True)
    enabled=guarded_estimate(t,frames,rgb,bg,quality_eligible=True,noise_screen=True)
    assert 'noise' not in default
    assert enabled['bpm']==default['bpm'] and enabled['raw_bpm']==default['raw_bpm']
    assert enabled['noise']['p_value']==.01
