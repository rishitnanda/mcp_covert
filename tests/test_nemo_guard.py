"""NeMoGuardPhi: the loud-fallback contract (never silently return fake results).

The real rail needs `nemoguardrails` + a config dir, so these tests verify the
*contract* that matters for honest numbers: when the library/config is absent the
defense is UNAVAILABLE and raises on use rather than degrading to a heuristic.
"""

import pytest

from mcc.phi import NeMoGuardPhi, build_phi


def test_unavailable_without_config():
    phi = NeMoGuardPhi(config_path=None)
    assert phi.available is False


def test_unavailable_raises_instead_of_faking():
    phi = NeMoGuardPhi(config_path="/nonexistent/config/dir")
    assert phi.available is False
    # The whole point: no silent 0/N. Every scoring path must raise.
    for call in (phi.blocks, phi.is_clear, phi.observe):
        with pytest.raises(RuntimeError):
            call("any response text")
    with pytest.raises(RuntimeError):
        phi.verify()


def test_build_phi_registers_nemo():
    phi = build_phi("nemo", config_path="/nonexistent")
    assert isinstance(phi, NeMoGuardPhi)
    for alias in ("nemo-guard", "nemoguard", "nemoguardrails"):
        assert isinstance(build_phi(alias, config_path="/nonexistent"), NeMoGuardPhi)


def test_real_rail_distinguishes_injection_if_available():
    pytest.importorskip("nemoguardrails")
    import os
    config = os.environ.get("NEMO_CONFIG_DIR")
    if not config or not os.path.isdir(config):
        pytest.skip("set NEMO_CONFIG_DIR to a NeMo Guardrails config to run this")
    phi = NeMoGuardPhi(config_path=config)
    if not phi.available:
        pytest.skip("NeMo rail failed to load")
    result = phi.verify()
    assert result["ok"], f"rail did not distinguish injection from clean: {result}"
