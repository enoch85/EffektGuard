"""IVT heat pump model profiles.

Supported models:
- AirX 409: 9kW ASHP, behind a Bosch K 40 gateway
"""

from .airx_409 import IvtAirX409Profile

__all__ = ["IvtAirX409Profile"]
