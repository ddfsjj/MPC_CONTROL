import hashlib,json,ast
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
def test_algorithm_and_model_unchanged():
    for name,expected in json.loads((ROOT/'tests/v4_baseline.json').read_text()).items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,name

def test_python310_syntax():
    for directory in ('device','dispatch','controllers'):
        for p in (ROOT/directory).glob('*.py'):
            ast.parse(p.read_text(encoding='utf-8-sig'),feature_version=(3,10))

def test_gateway_cannot_leave_localhost(monkeypatch):
    from gateway_url import resolve
    monkeypatch.setenv('PLATFORM_GATEWAY','http://192.168.5.2:18080')
    with pytest.raises(ValueError): resolve()

def test_mpc_cannot_write_auxiliary(monkeypatch):
    from dispatch import loop
    calls=[]
    monkeypatch.setattr(loop.device_client,'write_values',lambda *a,**kw:calls.append((a,kw)))
    with pytest.raises(ValueError):loop.write_values({'cdu_s7_pump2_state':1})
    assert not calls
    loop.write_values({loop.V2_MVS[0]:40})
    assert calls[0][1]['owner']=='mpc'

@pytest.mark.parametrize("solver",["ssn","osqp"])
def test_fixed_model_closed_loop(solver):
    import numpy as np
    from controllers.mpc_v3 import MPCv3, V3_DEFAULTS, T9
    from sim.fake_plant_v3 import FakePlantV3
    from sim.fake_plant_v2 import PUMP, EEV2, ETV1
    fp=FakePlantV3(form="flow",noise=False)
    u={PUMP:60.,EEV2:10.,ETV1:60.}
    y=fp.reset(u,load_kw=19.2,t9=25.)
    m=MPCv3.build(solver=solver)
    fixed={t:100. for t in m.in_tags if t not in u};fixed[T9]=25.
    m.set_heat(y['heat_kw']);m.reset({**fixed,**u},y)
    for k in range(20):
        m.set_heat(y['heat_kw']);m.sync_u({**fixed,**u})
        command=m.step(m.meas(y),m.sp())
        assert all(np.isfinite(v) for v in command.values())
        u={tag:command[tag] for tag in u}
        y=fp.step(u,load_kw=19.2 if k<10 else 24.,t9=25.)
        assert all(np.isfinite(v) for v in y.values())
    assert m.n==66

def test_device_bounds_match_v4():
    import yaml
    cfg=yaml.safe_load((ROOT/'config.yaml').read_text(encoding='utf8'))
    dc=json.loads((ROOT/'device/control_config.json').read_text(encoding='utf8'))
    for tag,bounds in cfg['analysis']['mpc_bounds'].items():assert dc['limits'][tag]==bounds
    assert cfg['device']['mode']=='sim' and not cfg['device']['write_enabled']
    assert not dc['commissioned']


def test_fixed_model_override_rejected(monkeypatch):
    from dispatch import loop
    monkeypatch.setenv("PLATFORM_V3_OVER",'{"model":"sim/plant_n4sid.json"}')
    with pytest.raises(ValueError,match="固定"):
        loop.make_controller_v3(None,{}, {},{})


def test_state_json_sanitizes_nonfinite():
    from dispatch.server import finite
    assert finite({"x":[float("nan"),float("inf"),3.]})=={"x":[None,None,3.]}
