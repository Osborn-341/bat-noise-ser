"""Tests for SNR mixing (stage 2).  numpy only -- runs without torch."""

import numpy as np
import pytest

from ser.noise import NoiseMixer, NoiseSpec, mix_at_snr, rms, snr_db


def test_mix_hits_requested_snr():
    rng = np.random.default_rng(0)
    clean = rng.standard_normal(40000).astype(np.float32) * 0.1
    noise = rng.standard_normal(40000).astype(np.float32)
    for target in (20.0, 10.0, 0.0, -5.0):
        mixed = mix_at_snr(clean, noise, target)
        added = mixed - clean
        assert abs(snr_db(clean, added) - target) < 0.05


def test_noise_only_touches_valid_region():
    """Short clip: the zero padding must stay exactly zero."""
    clean = np.ones(40000, dtype=np.float32) * 0.2
    clean[30000:] = 0.0  # simulate padding
    info = {"start": 0, "valid": 30000, "pad": 10000}
    mixer = NoiseMixer(NoiseSpec(kind="white", snr_db=10.0, seed=0))
    out = mixer(clean, info, index=0)
    assert np.all(out[30000:] == 0.0), "padding must not receive noise"
    assert not np.allclose(out[:30000], clean[:30000])


def test_deterministic_given_spec_and_index():
    clean = np.random.default_rng(1).standard_normal(40000).astype(np.float32) * 0.1
    info = {"start": 0, "valid": 40000, "pad": 0}
    m1 = NoiseMixer(NoiseSpec(kind="white", snr_db=5.0, seed=7))
    m2 = NoiseMixer(NoiseSpec(kind="white", snr_db=5.0, seed=7))
    assert np.array_equal(m1(clean, info, 3), m2(clean, info, 3))
    # a different index draws different noise
    assert not np.array_equal(m1(clean, info, 3), m1(clean, info, 4))


def test_babble_uses_pool_and_keeps_length():
    pool = [np.random.default_rng(i).standard_normal(40000).astype(np.float32) * 0.05
            for i in range(8)]
    mixer = NoiseMixer(NoiseSpec(kind="babble", snr_db=0.0, seed=0, n_sources=4), pool=pool)
    clean = np.random.default_rng(9).standard_normal(40000).astype(np.float32) * 0.1
    out = mixer(clean, {"start": 0, "valid": 40000, "pad": 0}, 0)
    assert out.shape == clean.shape
    assert abs(snr_db(clean, out - clean) - 0.0) < 0.05


def test_babble_requires_pool():
    with pytest.raises(ValueError):
        NoiseMixer(NoiseSpec(kind="babble", snr_db=0.0))


def test_bad_spec_and_shapes():
    with pytest.raises(ValueError):
        NoiseSpec(kind="music", snr_db=0.0)
    with pytest.raises(ValueError):
        mix_at_snr(np.zeros(10, dtype=np.float32), np.zeros(11, dtype=np.float32), 0.0)


def test_rms_of_silence_is_finite():
    assert np.isfinite(rms(np.zeros(100, dtype=np.float32)))


# ------------------------------------------------------- training-time mixer


def test_random_mixer_p_zero_is_identity():
    from ser.noise import RandomNoiseMixer

    clean = np.random.default_rng(0).standard_normal(40000).astype(np.float32) * 0.1
    mixer = RandomNoiseMixer(kinds=("white",), p=0.0)
    out = mixer(clean, {"start": 0, "valid": 40000, "pad": 0}, 0)
    assert np.array_equal(out, clean)


def test_random_mixer_snr_stays_in_range():
    from ser.noise import RandomNoiseMixer

    clean = np.ones(40000, dtype=np.float32) * 0.2
    info = {"start": 0, "valid": 40000, "pad": 0}
    mixer = RandomNoiseMixer(kinds=("white",), snr_range=(-5.0, 20.0), p=1.0)
    for i in range(5):
        out = mixer(clean, info, i)
        measured = snr_db(clean, out - clean)
        assert -5.5 <= measured <= 20.5, measured


def test_random_mixer_varies_between_calls():
    from ser.noise import RandomNoiseMixer

    clean = np.ones(40000, dtype=np.float32) * 0.2
    info = {"start": 0, "valid": 40000, "pad": 0}
    mixer = RandomNoiseMixer(kinds=("white",), p=1.0)
    a = mixer(clean, info, 0)
    b = mixer(clean, info, 0)
    assert not np.array_equal(a, b), "training noise should differ between epochs"


def test_random_mixer_requires_babble_pool():
    from ser.noise import RandomNoiseMixer

    with pytest.raises(ValueError):
        RandomNoiseMixer(kinds=("babble",), p=0.5)


# --------------------------------------------------------- localised noise


def test_local_time_window_touches_only_that_window():
    from ser.noise import LocalNoiseMixer, LocalNoiseSpec

    clean = np.random.default_rng(0).standard_normal(40000).astype(np.float32) * 0.1
    info = {"start": 0, "valid": 40000, "pad": 0}
    mixer = LocalNoiseMixer(LocalNoiseSpec(snr_db=0.0, time_span=(0.45, 0.10)))
    out = mixer(clean, info, 0)

    t0, t1 = mixer.window(40000)
    assert t0 == 18000 and t1 == 22000
    assert np.array_equal(out[:t0], clean[:t0]), "before the window must be untouched"
    assert np.array_equal(out[t1:], clean[t1:]), "after the window must be untouched"
    assert not np.array_equal(out[t0:t1], clean[t0:t1])


def test_local_time_snr_is_measured_inside_window():
    from ser.noise import LocalNoiseMixer, LocalNoiseSpec

    clean = np.ones(40000, dtype=np.float32) * 0.2
    info = {"start": 0, "valid": 40000, "pad": 0}
    mixer = LocalNoiseMixer(LocalNoiseSpec(snr_db=5.0, time_span=(0.40, 0.20)))
    out = mixer(clean, info, 0)
    t0, t1 = mixer.window(40000)
    measured = snr_db(clean[t0:t1], out[t0:t1] - clean[t0:t1])
    assert abs(measured - 5.0) < 0.1, measured


def test_local_band_noise_stays_in_band():
    from ser.noise import LocalNoiseMixer, LocalNoiseSpec

    sr = 16000
    clean = np.zeros(40000, dtype=np.float32)
    info = {"start": 0, "valid": 40000, "pad": 0}
    mixer = LocalNoiseMixer(LocalNoiseSpec(snr_db=0.0, band_hz=(500.0, 1500.0)), sample_rate=sr)
    out = mixer(clean, info, 0)  # clean is silence -> output is the noise itself

    spec = np.abs(np.fft.rfft(out.astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(len(out), 1.0 / sr)
    in_band = spec[(freqs >= 500) & (freqs <= 1500)].sum()
    assert in_band / spec.sum() > 0.99


def test_local_noise_deterministic_and_validated():
    from ser.noise import LocalNoiseMixer, LocalNoiseSpec

    with pytest.raises(ValueError):
        LocalNoiseMixer(LocalNoiseSpec(snr_db=0.0))  # neither span nor band
    with pytest.raises(ValueError):
        LocalNoiseMixer(LocalNoiseSpec(snr_db=0.0, time_span=(0.9, 0.5)))

    clean = np.random.default_rng(2).standard_normal(40000).astype(np.float32)
    info = {"start": 0, "valid": 40000, "pad": 0}
    m1 = LocalNoiseMixer(LocalNoiseSpec(snr_db=0.0, time_span=(0.45, 0.10), seed=3))
    m2 = LocalNoiseMixer(LocalNoiseSpec(snr_db=0.0, time_span=(0.45, 0.10), seed=3))
    assert np.array_equal(m1(clean, info, 5), m2(clean, info, 5))


# ------------------------------------------------- band-limited augmentation


def test_band_option_confines_noise_energy():
    """With clean = silence the output *is* the injected noise."""
    from ser.noise import RandomNoiseMixer

    clean = np.zeros(40000, dtype=np.float32)
    info = {"start": 0, "valid": 40000, "pad": 0}
    mixer = RandomNoiseMixer(
        kinds=("white",), p=1.0, band_prob=1.0,
        band_lo=(300.0, 1500.0), band_width=(200.0, 500.0),
    )
    sr = 16000
    for i in range(3):
        out = mixer(clean, info, i)
        power = np.abs(np.fft.rfft(out.astype(np.float64))) ** 2
        freqs = np.fft.rfftfreq(len(out), 1.0 / sr)
        assert power[freqs > 2000].sum() / power.sum() < 1e-3
        assert power[freqs < 250].sum() / power.sum() < 1e-3


def test_band_option_off_keeps_full_band_noise():
    from ser.noise import RandomNoiseMixer

    clean = np.zeros(40000, dtype=np.float32)
    info = {"start": 0, "valid": 40000, "pad": 0}
    mixer = RandomNoiseMixer(kinds=("white",), p=1.0, band_prob=0.0)
    out = mixer(clean, info, 0)
    power = np.abs(np.fft.rfft(out.astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(len(out), 1.0 / 16000)
    assert power[freqs > 3000].sum() / power.sum() > 0.3
