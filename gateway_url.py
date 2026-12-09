"""Resolve only the local device authority; never probe an external gateway."""
from device.client import base_url

def resolve(cfg=None):
    return base_url()

def info(cfg=None):
    return base_url(), "RK local device authority"
