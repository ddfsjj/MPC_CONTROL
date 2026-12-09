import pytest
@pytest.fixture(autouse=True)
def no_real_plc(monkeypatch):
    from device.transport import PLCTransport
    original=PLCTransport._client
    def guarded(self):
        if self.client is None: raise AssertionError("Offline tests cannot connect to PLC")
        return original(self)
    monkeypatch.setattr(PLCTransport,"_client",guarded)
