"""Lognormal shadowing and Rayleigh fading. Capacity is in bytes per second."""

import numpy as np


class WirelessChannel:
    def __init__(self, W=1e6, gamma_dB=35, distance=20, beta=2, sigma_dB=4, mu_dB=0):
        self.W = W
        self.gamma = 10 ** (gamma_dB / 10)
        self.distance = distance
        self.beta = beta
        self.sigma_dB = sigma_dB
        self.mu_dB = mu_dB
        self.current_channel_gain = None
        self.current_capacity = None
        self.channel_components = None

    def generate_channel_state(self):
        path_loss = self.distance**self.beta
        shadowing_dB = np.random.normal(self.mu_dB, self.sigma_dB)
        shadowing = 10 ** (shadowing_dB / 10)
        fast_fading_real = np.random.normal(0, 1 / np.sqrt(2))
        fast_fading_imag = np.random.normal(0, 1 / np.sqrt(2))
        fast_fading_complex = fast_fading_real + 1j * fast_fading_imag
        fast_fading = np.abs(fast_fading_complex) ** 2
        channel_gain_squared = (1 / path_loss) * shadowing * fast_fading
        components = {
            "path_loss": path_loss,
            "shadowing_dB": shadowing_dB,
            "shadowing": shadowing,
            "fast_fading_complex": fast_fading_complex,
            "fast_fading": fast_fading,
            "channel_gain_squared": channel_gain_squared,
        }
        self.channel_components = components
        self.current_channel_gain = np.sqrt(channel_gain_squared)
        return components

    def calculate_capacity(self, regenerate_channel=True):
        if regenerate_channel or self.current_channel_gain is None:
            self.generate_channel_state()
        channel_gain_squared = self.current_channel_gain**2
        capacity_bps = self.W * np.log2(1 + self.gamma * channel_gain_squared)
        capacity_bytes_per_sec = capacity_bps / 8
        self.current_capacity = capacity_bytes_per_sec
        return capacity_bytes_per_sec

    def get_channel_details(self):
        if self.current_capacity is None:
            self.calculate_capacity()
        return {
            "capacity_Mbps": (self.current_capacity * 8) / 1e6,
            "channel_gain": self.current_channel_gain,
            "components": self.channel_components,
        }
